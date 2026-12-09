#pragma once

#include <optional>

#include "cstone/sfc/box.hpp"
#include "cstone/traversal/groups.hpp"

#include "sph/particles_data.hpp"
#include "sph/sph_gpu.hpp"

namespace sph
{

void findNeighborsSfc(const GroupView& groups, sphexa::ParticlesData<cstone::execution::Gpu>& d,
                      const cstone::Box<SphTypes::CoordinateType>& box, bool subgroups = false,
                      std::optional<cstone::LocalIndex> totalBodies = std::nullopt);

template<class Th, class KeyType>
extern bool updateSmoothingLengthGpu(const GroupView&, unsigned ng0, const unsigned* nc, Th* h, KeyType* keys);

template<class T, class Dataset>
extern void updateSmoothingLengthIterativeGpu(const GroupView&, Dataset& d, const cstone::Box<T>& box);

} // namespace sph
