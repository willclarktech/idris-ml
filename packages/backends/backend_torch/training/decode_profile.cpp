/* Decode profile for the torch backend; the measurements, their
 * switches and the step boundaries are described in decode_profile.h. */
#include "decode_profile.h"
#include <ATen/record_function.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>
#include <torch/torch.h>
#include "intermediates.h"
#include "profiling.h"
#ifdef __APPLE__
#include <mach/mach.h>
#else
#include <unistd.h>
#endif

extern c10::Device g_torch_target_device;

bool g_decode_profile_ops = false;

namespace {

bool g_profile_enabled = false;

using Clock = std::chrono::steady_clock;

/* Matmul..Sampling are the OpClass tags; Other is every libtorch op
 * outside a tagged scope; Host is the rest of the step's wall time. */
constexpr int kClassCount = 7;
constexpr int kOtherClass = 5;
constexpr int kHostClass = 6;
constexpr std::array<const char*, kClassCount> kClassNames = {
    "matmul", "attention", "norm", "embedding", "sampling", "other", "host"};

/* Bounds. Steps past kMaxSteps are counted, not kept. The resident
 * memory series halves itself (keeping every other sample, doubling
 * the period) when it reaches kMaxSamples, so it always spans the
 * whole run. */
constexpr size_t kMaxSteps = 4096;
constexpr size_t kMaxSamples = 2048;
constexpr long kDefaultSamplePeriodMs = 100;

struct ResidentMemory {
	long resident_bytes;
	long footprint_bytes; /* macOS phys_footprint, which counts Metal buffers; -1 elsewhere */
};

struct Sample {
	double t_ms;
	ResidentMemory memory;
};

struct Step {
	long index;
	double wall_ms;
	long ops;
	std::array<double, kClassCount> class_ms;
	long host_reads;
	long copies;
	long live_begin;
	long live_peak;
	long live_end;
	long live_bytes_end;
	ResidentMemory memory_end;
};

struct Profile {
	bool ops = false;
	bool live = false;
	bool rss = false;
	bool sync = false;
	std::string out_path = "decode-profile.json";
	Clock::time_point run_start;

	bool in_step = false;
	Clock::time_point step_start;
	std::thread::id step_thread;
	Step current{};
	long saved_peak_live = 0;
	std::vector<Step> steps;
	long steps_dropped = 0;

	std::atomic<bool> sampler_stop{false};
	long sample_period_ms = kDefaultSamplePeriodMs;
	std::vector<Sample> samples;
	std::thread sampler;

	at::CallbackHandle callback = 0;
};

Profile& profile() {
	static Profile instance;
	return instance;
}

thread_local int t_tagged_depth = 0;
thread_local int t_aten_depth = 0;

double ms_between(Clock::time_point from, Clock::time_point to) {
	return std::chrono::duration<double, std::milli>(to - from).count();
}

ResidentMemory read_resident_memory() {
#ifdef __APPLE__
	ResidentMemory memory{-1, -1};
	mach_task_basic_info_data_t basic{};
	mach_msg_type_number_t basic_count = MACH_TASK_BASIC_INFO_COUNT;
	if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&basic),
	              &basic_count) == KERN_SUCCESS)
		memory.resident_bytes = static_cast<long>(basic.resident_size);
	task_vm_info_data_t vm{};
	mach_msg_type_number_t vm_count = TASK_VM_INFO_COUNT;
	if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &vm_count) ==
	    KERN_SUCCESS)
		memory.footprint_bytes = static_cast<long>(vm.phys_footprint);
	return memory;
#else
	ResidentMemory memory{-1, -1};
	FILE* statm = std::fopen("/proc/self/statm", "r");
	if (statm == nullptr) return memory;
	std::array<char, 128> line{};
	if (std::fgets(line.data(), static_cast<int>(line.size()), statm) != nullptr) {
		const char* end = line.data() + std::strlen(line.data());
		long total_pages = 0;
		long resident_pages = 0;
		const auto total = std::from_chars(line.data(), end, total_pages);
		if (total.ec == std::errc() && total.ptr < end &&
		    std::from_chars(total.ptr + 1, end, resident_pages).ec == std::errc())
			memory.resident_bytes = resident_pages * sysconf(_SC_PAGESIZE);
	}
	std::fclose(statm);
	return memory;
#endif
}

/* Only this thread touches the samples until finish() joins it. */
void sampler_loop() {
	auto& p = profile();
	constexpr auto kStopCheck = std::chrono::milliseconds(20);
	while (!p.sampler_stop.load()) {
		const Sample sample{ms_between(p.run_start, Clock::now()), read_resident_memory()};
		if (p.samples.size() >= kMaxSamples) {
			size_t kept = 0;
			for (size_t i = 0; i < p.samples.size(); i += 2)
				p.samples[kept++] = p.samples[i];
			p.samples.resize(kept);
			p.sample_period_ms *= 2;
		}
		p.samples.push_back(sample);
		const auto next = Clock::now() + std::chrono::milliseconds(p.sample_period_ms);
		while (!p.sampler_stop.load() && Clock::now() < next)
			std::this_thread::sleep_for(kStopCheck);
	}
}

void synchronize_device() {
	if (g_torch_target_device.is_mps())
		torch::mps::synchronize();
	else if (g_torch_target_device.is_cuda())
		torch::cuda::synchronize(); // GCOVR_EXCL_LINE — CUDA-only branch; CI runs the CPU device
}

bool in_step_on_this_thread() {
	auto& p = profile();
	return p.in_step && p.step_thread == std::this_thread::get_id();
}

/* RecordFunction observer: counts host reads and copies at any depth,
 * and times outermost libtorch ops that no tagged scope covers. */
struct AtenContext : at::ObserverContext {
	Clock::time_point start;
	bool timed = false;
};

std::unique_ptr<at::ObserverContext> on_aten_start(const at::RecordFunction& fn) {
	auto context = std::make_unique<AtenContext>();
	if (!in_step_on_this_thread()) return context;
	auto& p = profile();
	const char* name = fn.name();
	if (std::strcmp(name, "aten::_local_scalar_dense") == 0)
		p.current.host_reads++;
	else if (std::strcmp(name, "aten::_to_copy") == 0)
		p.current.copies++;
	if (t_aten_depth == 0 && t_tagged_depth == 0) {
		context->timed = true;
		context->start = Clock::now();
	}
	t_aten_depth++;
	return context;
}

void on_aten_end(const at::RecordFunction& fn, at::ObserverContext* context) {
	(void)fn;
	auto* aten = static_cast<AtenContext*>(context);
	if (!in_step_on_this_thread()) return;
	if (t_aten_depth > 0) t_aten_depth--;
	if (aten != nullptr && aten->timed)
		profile().current.class_ms[kOtherClass] += ms_between(aten->start, Clock::now());
}

long live_storage_bytes() {
	std::unordered_set<const void*> seen;
	long bytes = 0;
	for (auto* tensor : intermediates_torch) {
		if (tensor == nullptr || !tensor->defined() || !tensor->has_storage()) continue;
		const auto& storage = tensor->storage();
		if (seen.insert(storage.unsafeGetStorageImpl()).second)
			bytes += static_cast<long>(storage.nbytes());
	}
	return bytes;
}

void write_json(const Profile& p, const ResidentMemory& peak) {
	FILE* out = std::fopen(p.out_path.c_str(), "w");
	if (out == nullptr) {
		std::fprintf(stderr, "decode profile: cannot write %s; the profile is lost\n",
		             p.out_path.c_str());
		return;
	}
	std::fprintf(out,
	             "{\n  \"measures\": {\"ops\": %s, \"live\": %s, \"rss\": %s, \"sync\": %s},\n",
	             p.ops ? "true" : "false", p.live ? "true" : "false", p.rss ? "true" : "false",
	             p.sync ? "true" : "false");
	std::fprintf(out, "  \"device\": \"%s\",\n", g_torch_target_device.str().c_str());
	std::fprintf(out, "  \"op_classes\": [");
	for (int c = 0; c < kClassCount; c++)
		std::fprintf(out, "%s\"%s\"", c == 0 ? "" : ", ", kClassNames.at(c));
	std::fprintf(out, "],\n  \"steps_dropped\": %ld,\n  \"steps\": [\n", p.steps_dropped);
	for (size_t i = 0; i < p.steps.size(); i++) {
		const Step& s = p.steps[i];
		std::fprintf(out, "    {\"step\": %ld, \"wall_ms\": %.3f, \"ops\": %ld", s.index, s.wall_ms,
		             s.ops);
		if (p.ops) {
			std::fprintf(out, ", \"class_ms\": {");
			for (int c = 0; c < kClassCount; c++)
				std::fprintf(out, "%s\"%s\": %.3f", c == 0 ? "" : ", ", kClassNames.at(c),
				             s.class_ms.at(c));
			std::fprintf(out, "}, \"host_reads\": %ld, \"copies\": %ld", s.host_reads, s.copies);
		}
		if (p.live)
			std::fprintf(out,
			             ", \"live_begin\": %ld, \"live_peak\": %ld, \"live_end\": %ld, "
			             "\"live_bytes_end\": %ld",
			             s.live_begin, s.live_peak, s.live_end, s.live_bytes_end);
		if (p.rss)
			std::fprintf(out, ", \"resident_bytes_end\": %ld, \"footprint_bytes_end\": %ld",
			             s.memory_end.resident_bytes, s.memory_end.footprint_bytes);
		std::fprintf(out, "}%s\n", i + 1 < p.steps.size() ? "," : "");
	}
	std::fprintf(out, "  ]");
	if (p.rss) {
		std::fprintf(out,
		             ",\n  \"resident_peak_bytes\": %ld,\n  \"footprint_peak_bytes\": %ld,\n"
		             "  \"sample_period_ms\": %ld,\n  \"samples\": [",
		             peak.resident_bytes, peak.footprint_bytes, p.sample_period_ms);
		for (size_t i = 0; i < p.samples.size(); i++)
			std::fprintf(out, "%s[%.1f, %ld, %ld]", i == 0 ? "" : ", ", p.samples[i].t_ms,
			             p.samples[i].memory.resident_bytes, p.samples[i].memory.footprint_bytes);
		std::fprintf(out, "]");
	}
	std::fprintf(out, "\n}\n");
	std::fclose(out);
}

double mib(long bytes) {
	return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

void print_table(const Profile& p, const ResidentMemory& peak) {
	double wall = 0;
	std::array<double, kClassCount> totals{};
	long host_reads = 0;
	long copies = 0;
	for (const Step& s : p.steps) {
		wall += s.wall_ms;
		for (int c = 0; c < kClassCount; c++)
			totals.at(c) += s.class_ms.at(c);
		host_reads += s.host_reads;
		copies += s.copies;
	}
	std::fprintf(stderr, "\n=== decode profile: %zu steps on %s, %.1f ms ===\n", p.steps.size(),
	             g_torch_target_device.str().c_str(), wall);
	if (p.ops) {
		std::fprintf(stderr, "%-10s %12s %7s\n", "op class", "ms", "%");
		for (int c = 0; c < kClassCount; c++)
			std::fprintf(stderr, "%-10s %12.1f %6.1f%%\n", kClassNames.at(c), totals.at(c),
			             wall > 0 ? 100.0 * totals.at(c) / wall : 0.0);
		std::fprintf(stderr, "host reads %ld, copies %ld%s\n", host_reads, copies,
		             p.sync ? " (sync: device synchronised after each tagged op)" : "");
	}
	if (p.live || p.rss) {
		std::fprintf(stderr, "%5s %10s %6s", "step", "wall ms", "ops");
		if (p.live) std::fprintf(stderr, " %10s %10s %10s", "live peak", "live end", "live MiB");
		if (p.rss) std::fprintf(stderr, " %10s", "RSS MiB");
		std::fprintf(stderr, "\n");
		for (const Step& s : p.steps) {
			std::fprintf(stderr, "%5ld %10.1f %6ld", s.index, s.wall_ms, s.ops);
			if (p.live)
				std::fprintf(stderr, " %10ld %10ld %10.1f", s.live_peak, s.live_end,
				             mib(s.live_bytes_end));
			if (p.rss) std::fprintf(stderr, " %10.1f", mib(s.memory_end.resident_bytes));
			std::fprintf(stderr, "\n");
		}
	}
	if (p.rss) {
		std::fprintf(stderr, "resident peak %.1f MiB", mib(peak.resident_bytes));
		if (peak.footprint_bytes >= 0)
			std::fprintf(stderr, ", footprint peak %.1f MiB", mib(peak.footprint_bytes));
		std::fprintf(stderr, " (%zu samples)\n", p.samples.size());
	}
	std::fprintf(stderr, "written to %s\n", p.out_path.c_str());
}

bool g_finished = false;

void finish() {
	auto& p = profile();
	if (!g_profile_enabled || g_finished) return;
	g_finished = true;
	if (p.in_step) decode_profile_step_end(prof_op_count_torch);
	if (p.sampler.joinable()) {
		p.sampler_stop.store(true);
		p.sampler.join();
	}
	if (p.callback != 0) at::removeCallback(p.callback);
	p.ops = g_decode_profile_ops;
	g_decode_profile_ops = false;
	ResidentMemory peak{-1, -1};
	const auto take_peak = [&peak](const ResidentMemory& memory) {
		peak.resident_bytes = std::max(peak.resident_bytes, memory.resident_bytes);
		peak.footprint_bytes = std::max(peak.footprint_bytes, memory.footprint_bytes);
	};
	for (const Sample& s : p.samples)
		take_peak(s.memory);
	if (p.rss)
		for (const Step& s : p.steps)
			take_peak(s.memory_end);
	write_json(p, peak);
	print_table(p, peak);
}

void configure() {
	const char* measures = std::getenv("IDRISML_DECODE_PROFILE");
	if (measures == nullptr || measures[0] == '\0') return;
	auto& p = profile();
	const std::string list(measures);
	size_t from = 0;
	while (from <= list.size()) {
		size_t comma = list.find(',', from);
		if (comma == std::string::npos) comma = list.size();
		const std::string token = list.substr(from, comma - from);
		if (token == "ops")
			g_decode_profile_ops = true;
		else if (token == "live")
			p.live = true;
		else if (token == "rss")
			p.rss = true;
		else if (token == "sync")
			p.sync = true;
		else if (token == "all")
			g_decode_profile_ops = p.live = p.rss = true;
		else if (!token.empty())
			std::fprintf(stderr,
			             "decode profile: unknown measure '%s' in IDRISML_DECODE_PROFILE, ignored "
			             "(known: ops, live, rss, sync, all)\n",
			             token.c_str());
		from = comma + 1;
	}
	if (!g_decode_profile_ops && !p.live && !p.rss) return;
	const char* out_path = std::getenv("IDRISML_DECODE_PROFILE_OUT");
	if (out_path != nullptr && out_path[0] != '\0') p.out_path = out_path;
	p.run_start = Clock::now();
	if (g_decode_profile_ops)
		p.callback = at::addGlobalCallback(at::RecordFunctionCallback(&on_aten_start, &on_aten_end)
		                                       .scopes({at::RecordScope::FUNCTION}));
	if (p.rss) p.sampler = std::thread(sampler_loop);
	p.steps.reserve(64);
	std::atexit(finish);
	g_profile_enabled = true;
}

} // namespace

void decode_profile_step_begin(void) {
	static const bool configured = (configure(), true);
	(void)configured;
	if (!g_profile_enabled || g_finished) return;
	auto& p = profile();
	if (p.in_step) decode_profile_step_end(prof_op_count_torch);
	p.current = Step{};
	p.current.index = static_cast<long>(p.steps.size()) + p.steps_dropped;
	if (p.live) {
		p.saved_peak_live = g_torch_peak_live_intermediates;
		p.current.live_begin = static_cast<long>(intermediates_torch.size());
		g_torch_peak_live_intermediates = p.current.live_begin;
	}
	p.step_thread = std::this_thread::get_id();
	t_aten_depth = 0;
	p.in_step = true;
	p.step_start = Clock::now();
}

void decode_profile_step_end(long op_count) {
	if (!g_profile_enabled) return;
	auto& p = profile();
	if (!p.in_step) return;
	if (p.sync) synchronize_device();
	const auto now = Clock::now();
	p.in_step = false;
	Step& s = p.current;
	s.wall_ms = ms_between(p.step_start, now);
	s.ops = op_count;
	double attributed = 0;
	for (int c = 0; c < kHostClass; c++)
		attributed += s.class_ms.at(c);
	if (g_decode_profile_ops) s.class_ms.at(kHostClass) = std::max(0.0, s.wall_ms - attributed);
	if (p.live) {
		s.live_peak = g_torch_peak_live_intermediates;
		s.live_end = static_cast<long>(intermediates_torch.size());
		s.live_bytes_end = live_storage_bytes();
		g_torch_peak_live_intermediates = std::max(p.saved_peak_live, s.live_peak);
	}
	if (p.rss) s.memory_end = read_resident_memory();
	if (p.steps.size() < kMaxSteps)
		p.steps.push_back(s);
	else
		p.steps_dropped++;
}

void decode_profile_enter_op(void) {
	t_tagged_depth++;
}

void decode_profile_record_op(OpClass op_class, Clock::time_point start) {
	t_tagged_depth--;
	if (t_tagged_depth > 0 || !in_step_on_this_thread()) return;
	if (profile().sync) synchronize_device();
	profile().current.class_ms.at(static_cast<int>(op_class)) += ms_between(start, Clock::now());
}

extern "C" void torch_decode_profile_finish(void) {
	finish();
}
