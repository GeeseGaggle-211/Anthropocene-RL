using System;
using System.Collections.Generic;
using System.Linq;
using Anthropocene.Simulation;
using static LandscapeCases;

// The sole feature supplied in addition to a public proposal comes from the
// ordinary DecisionHost outlook query. Diagnostics below are outcome labels.
internal static class ServiceCases
{
    internal static object Estimate(WorldState view, int owner, ElderPlan plan, PlanningIndex index)
    {
        var rows = ElderOutlook.Project(view, owner, plan, index);
        return new
        {
            plan.Camp,
            items = rows.ToDictionary(r => r.Item, r => new[] {
                r.Produced.Low, r.Produced.High, r.Demand.Low, r.Demand.High,
                r.Shortfall.Low, r.Shortfall.High, r.Closing.Low, r.Closing.High
            })
        };
    }

    internal static object Outcomes(TurnRecord record, HashSet<int> camps)
    {
        var d = record.Demographics.Where(x => camps.Contains(x.Camp)).ToArray();
        var work = record.Production.Where(x => camps.Contains(x.Camp));
        return new
        {
            births = d.Sum(x => x.GrossBirths),
            deaths = d.Sum(x => x.GrossDeaths),
            arrivals = d.Sum(x => x.Immigrated),
            exits = d.Sum(x => x.Emigrated),
            split = d.Sum(x => x.SplitOff),
            exposure = d.Sum(x => x.ExposureDeaths),
            crowding = d.Sum(x => x.CrowdingDeaths),
            disease = d.Sum(x => x.DiseaseDeaths),
            starvation = d.Sum(x => x.StarvationDeaths),
            additional = d.Sum(x => x.AdditionalDeaths),
            missing = d.Sum(x => Math.Max(0, x.FoodRequired - x.FoodConsumed)),
            production = work.GroupBy(x => x.Good.ToString()).ToDictionary(g => g.Key, g => g.Sum(x => x.Output))
        };
    }

    internal static object Resolve(byte[] save, WorldState view, int owner, PlanningResult ai, Proposal[] proposals)
    {
        var index = new PlanningIndex(view);
        var outlook = proposals.Select(q => q.plans.Select(p => Estimate(view, owner, p, index)).ToArray()).ToArray();
        object benchmark = null;
        var native = Run(save, owner, ai, null, first: (r, camps) => benchmark = Outcomes(r, camps));
        var observations = new List<object>();
        var labels = proposals.Select(q =>
            Run(save, owner, ai, q, first: (r, camps) => observations.Add(Outcomes(r, camps)))).ToArray();
        if (benchmark == null || labels.Length != observations.Count)
            throw new InvalidOperationException("Incomplete demographic accounting.");
        return new { native, benchmark, labels, observations, outlook };
    }
}
