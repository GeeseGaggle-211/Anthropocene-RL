using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;
using static LandscapeCases;

// The same public outlook available to a running Elder. Send it separately,
// before either the native reference or any intervention has been resolved.
internal static class PreviewCases
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };

    // Outcome labels only. Match the same covered camps and food activities
    // as Project. In particular Fishing belongs to mobile parties.
    private static object Comparable(TurnRecord record, Proposal order)
    {
        var camps = order.plans.Select(p => p.Camp).ToHashSet();
        var summaries = record.Demographics.Where(d => camps.Contains(d.Camp)).ToArray();
        var goods = record.Production.Where(r => camps.Contains(r.Camp)).GroupBy(r => r.Good.ToString());
        return new
        {
            camps = camps.Count,
            plant = summaries.Sum(d => d.TerrestrialFood),
            livestock = summaries.Sum(d => d.AnimalFood),
            fishing = record.Transfers.Where(t => t.Kind == "FisheryHarvest" && camps.Contains(t.Entity)).Sum(t => t.Food),
            made = goods.ToDictionary(g => g.Key, g => g.Sum(x => x.Output)),
            work = goods.ToDictionary(g => g.Key, g => g.Sum(x => x.WorkerIntervals)),
        };
    }

    private static object Exchange(TurnRecord record, HashSet<int> camps)
    {
        var deals = record.Trades.Where(x => camps.Contains(x.Requester) != camps.Contains(x.Responder));
        return deals.Select(x =>
        {
            bool buyer = camps.Contains(x.Requester);
            return new {
                received = (buyer ? x.Want : x.Give).ToString(),
                quantity = buyer ? x.WantQuantity : x.GiveQuantity,
                paid = (buyer ? x.Give : x.Want).ToString(),
                cost = buyer ? x.GiveQuantity : x.WantQuantity
            };
        }).ToArray();
    }

    internal static void Project(byte[] bytes, int owner, Proposal[] orders)
    {
        if (orders == null || orders.Length == 0) throw new InvalidOperationException("Missing preview catalog");
        var copy = SaveCodec.Load(bytes);
        var index = new PlanningIndex(copy);
        var outlook = orders.Select(q => q.plans.Select(p => ServiceCases.Estimate(copy, owner, p, index)).ToArray()).ToArray();
        Console.WriteLine(JsonSerializer.Serialize(new { outlook }, Json));
    }

    internal static void Emit(byte[] bytes, int owner, Proposal[] orders, Func<WorldState, ElderPlan> partner = null)
    {
        Project(bytes, owner, orders);
        var ai = AiPlanning.Decide(SaveCodec.Load(bytes));
        var execution = new List<Dictionary<string,int>>();
        var observations = new List<object>();
        var comparison = new List<object>();
        var ledgers = new List<object>();
        var labels = new List<Effects>();
        object benchmark = null;
        Effects Trial(Proposal order, LandscapeAudit audit)
        {
            int eligible = -1, residents = -1;
            var deals = new List<object>();
            var result = Run(bytes, owner, ai, order, audit, (r,c) =>
            {
                if (order == null) benchmark = ServiceCases.Outcomes(r,c);
                else
                {
                    observations.Add(ServiceCases.Outcomes(r,c));
                    comparison.Add(Comparable(r,order));
                }
                deals.Add(Exchange(r,c));
            }, partner, (r,c) => deals.Add(Exchange(r,c)), (world,_,_) =>
            {
                if (eligible >= 0) return;
                var homes = world.Camps.Where(c => c.Player == owner && c.Population > 0).ToArray();
                residents = homes.Length;
                eligible = homes.Count(c => Trade.Eligible(world,c));
            });
            ledgers.Add(new { eligible, residents, deals });
            return result;
        }
        var native = Trial(null, null);
        foreach (var order in orders)
        {
            var audit = new LandscapeAudit();
            labels.Add(Trial(order, audit));
            execution.Add(audit.Count);
        }
        if (benchmark == null || observations.Count != orders.Length) throw new InvalidOperationException("Missing first receipts");
        Console.WriteLine(JsonSerializer.Serialize(new { native, benchmark, labels, observations, execution, comparison, ledgers }, Json));
    }
}
