#pragma once

#include <compare>
#include <optional>
#include <stdexcept>
#include <variant>

#include "cstone/execution.hpp"
#include "cstone/traversal/groups.hpp"
#include "cstone/traversal/ijloop/cpu_alwaystraverse.hpp"
#include "cstone/traversal/ijloop/cpu_fullnblist.hpp"
#include "sph/sph_gpu.hpp"
#include "sph/types.hpp"

namespace sph
{

template<class NeighborhoodBuilder, cstone::execution::Policy Exec>
using NeighborhoodDataType = decltype(std::declval<NeighborhoodBuilder>().build(
    std::declval<Exec>(), std::declval<cstone::OctreeNsView<sph::SphTypes::CoordinateType, sph::SphTypes::KeyType>>(),
    std::declval<cstone::Box<sph::SphTypes::CoordinateType>>(), 0, std::declval<sph::GroupView>(),
    std::declval<sph::SphTypes::CoordinateType*>(), std::declval<sph::SphTypes::CoordinateType*>(),
    std::declval<sph::SphTypes::CoordinateType*>(), std::declval<sph::SphTypes::HydroType*>()));

template<class NeighborhoodBuilder, cstone::execution::Policy Exec>
using NeighborhoodSubgroupType =
    decltype(std::declval<NeighborhoodDataType<NeighborhoodBuilder, Exec>>().subgroup(std::declval<sph::GroupView>()));

struct NeighborhoodData
{
    NeighborhoodData() {}

    void disableNeighborLists() { useNeighborLists = false; }

    template<class Dataset, class T>
    void build(const GroupView& groups, Dataset& d, const cstone::Box<T>& box, bool /* subgroups */,
               std::optional<cstone::LocalIndex> totalBodies = std::nullopt)
    {
        neighborhood.emplace<0>();

        std::variant<cstone::ijloop::CpuAlwaysTraverseNeighborhoodBuilder,
                     cstone::ijloop::CpuFullNbListNeighborhoodBuilder>
            builder;

        if (useNeighborLists)
            builder = cstone::ijloop::CpuFullNbListNeighborhoodBuilder{d.ngmax};
        else
            builder = cstone::ijloop::CpuAlwaysTraverseNeighborhoodBuilder{d.ngmax};

        //! totalBodies is only supplied when the caller's particle count differs from the buffer size
        //! (e.g. the fluid-compacted count); 0 is a legitimate value, hence the explicit optional
        cstone::LocalIndex numBodies = totalBodies.value_or(d.size());

        std::visit(
            [&](auto const& nb)
            {
                neighborhood = nb.build(cstone::execution::cpu, d.treeView, box, numBodies, groups, d.x.data(),
                                        d.y.data(), d.z.data(), d.h.data());
            },
            builder);
    }

    template<class... Args>
    void ijLoop(cstone::ijloop::IjLoopData<Args...> ijData) const
    {
        std::visit([&](auto const& nb) { nb.ijLoop(std::move(ijData)); }, neighborhood);
    }

private:
    std::variant<NeighborhoodDataType<cstone::ijloop::CpuAlwaysTraverseNeighborhoodBuilder, cstone::execution::Cpu>,
                 NeighborhoodDataType<cstone::ijloop::CpuFullNbListNeighborhoodBuilder, cstone::execution::Cpu>>
         neighborhood;
    bool useNeighborLists = true;
};

} // namespace sph
