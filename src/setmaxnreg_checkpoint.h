#ifndef SETMAXNREG_CHECKPOINT_H
#define SETMAXNREG_CHECKPOINT_H

#include <fstream>
#include <string>
#include <vector>

// CTA-relative state shared by functional checkpointing and timing resume.
namespace setmaxnreg_checkpoint {
struct group {
  unsigned long long pc;
  unsigned action, target, issued, exited;
};
struct state {
  unsigned reserved, available;
  std::vector<unsigned> limits;
  std::vector<group> groups;
};

inline bool read(const char *path, unsigned warps, unsigned warp_size,
                 unsigned reserved, state &out, std::string &error) {
  std::ifstream in(path);
  unsigned count = 0, group_count = 0;
  if (!(in >> count >> group_count >> out.reserved >> out.available)) {
    error = "missing or malformed register checkpoint";
    return false;
  }
  if (count != warps || group_count != (warps + 3) / 4 ||
      out.reserved != reserved || out.available > reserved) {
    error = "register checkpoint does not match CTA reservation";
    return false;
  }
  out.limits.resize(count);
  out.groups.resize(group_count);
  unsigned long long accounted = out.available;
  for (unsigned &limit : out.limits) {
    if (!(in >> limit) || limit > reserved / (warp_size ? warp_size : 1)) {
      error = "invalid warp register limit";
      return false;
    }
    accounted +=
        ((static_cast<unsigned long long>(limit) + 3) & ~3ULL) * warp_size;
  }
  for (unsigned i = 0; i < group_count; ++i) {
    group &g = out.groups[i];
    unsigned group_warps = warps - 4 * i;
    if (group_warps > 4) group_warps = 4;
    const unsigned valid_mask = (1u << group_warps) - 1;
    if (!(in >> g.pc >> g.action >> g.target >> g.issued >> g.exited) ||
        g.action > 2 || g.issued > 15 || g.exited > 15 ||
        ((g.issued | g.exited) & ~valid_mask) ||
        (g.issued &&
         (g.action == 0 || g.target < 24 || g.target > 256 || g.target % 8))) {
      error = "invalid warpgroup register checkpoint";
      return false;
    }
    // Existing checkpoint restore cannot reconstruct exited warp contexts.
    if (g.exited) {
      error = "checkpoints with exited warps are not supported";
      return false;
    }
  }
  std::string extra;
  if (accounted != reserved || (in >> extra)) {
    error = "register checkpoint violates the reservation invariant";
    return false;
  }
  return true;
}
}  // namespace setmaxnreg_checkpoint
#endif
