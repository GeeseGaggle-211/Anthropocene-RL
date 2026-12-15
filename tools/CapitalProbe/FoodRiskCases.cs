using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using Anthropocene.Simulation;
using static OpportunityWorld;

// Resolve both hidden valuations against the very same full manual requests.
// Stock siblings begin at identical pre-opening physical and random states.
internal static class FoodRiskCases
{
    private static readonly double[] Stocks = { .15, 1.25, 6 };
    private static readonly double[] Asks = { .35, 2.2 };

    internal static int Emit(string[] args)
    {
        bool fresh = args[0] == "--household";
        if (fresh && (args.Length != 4 || args[3] is not ("views" or "targets" or "follow"))) return 2;
        bool relief = args[0] == "--relief" || fresh && args[3] == "targets";
        if (!fresh && (relief ? args.Length != 4 : args.Length is not (3 or 4) ||
            (args.Length == 4 && args[3] != "views"))) return 2;
        int seed = relief && !fresh ? int.Parse(args[3], CultureInfo.InvariantCulture) : 83;
        if (seed is not (73 or 79 or 83)) return 2;
        bool held = seed == 83;
        var stocks = held ? Stocks : new[] { .3, 1, 4 };
        int start = int.Parse(args[1], CultureInfo.InvariantCulture);
        int count = int.Parse(args[2], CultureInfo.InvariantCulture);
        int roots = fresh ? 24 : 48;
        if (start < 0 || start >= roots || count <= 0 || count > roots - start) return 2;
        var rng = new Random(seed);
        for (int k = 0; k < (fresh ? 17833769 : 15000439); ++k) rng.Next();
        for (int i = 0; i < start + count; ++i)
        {
            string panel = !held || i % 3 == 0 ? "mix" : i % 3 == 1 ? "fusion" : "frontier";
            var source = Make(seed, i, panel, rng);
            // Rotate within six-root blocks so a training species cannot encode
            // the lake and guaranteed first-tier switches in OpportunityWorld.
            // Reuse the existing reserve panel exactly for inspection.
            int kind = held ? (i / 3) % 8 : (i + i / 6 + (seed == 79 ? 2 : 0)) % 6;
            string species = HerdCases.Kinds[kind];
            UnionCases.Endow(source, species, rng, held);
            Home(source).Inventory.Wood = rng.Next(65, 111);
            if (i < start) continue;
            var frozen = SaveCodec.Save(source);
            for (int j = 0; j < stocks.Length; ++j)
            {
                var w = SaveCodec.Load(frozen);
                var c = Home(w);
                c.AnimalFood = c.AquaticFood = 0;
                c.PlantFood = stocks[j] * c.Population * w.Config.Consumption * w.Config.GenerationIntervals;
                int owner = TradeParticipation.OrdinarySlot(w);
                UnionCases.Query(w, owner, stocks.Length * i + j, panel, species, TradeGood.Food, Asks,
                    args.Length == 4 && args[3] == "views",
                    reserves: args[0] == "--reserves" || fresh && args[3] == "follow", relief: relief);
            }
        }
        return 0;
    }

    // Output only after projection. Retain realized first-turn use and animals,
    // in addition to both decisions' aggregate accounts.
    internal static object Relief(byte[] raw, int owner, double ask, LandscapeCases.Proposal[] proposals)
    {
        var ai = AiPlanning.Decide(SaveCodec.Load(raw));
        ElderPlan Partner(WorldState w) => OpportunityCases.Standing(w, Peer(w), TradeGood.Food, ask, true, false);
        object Run(LandscapeCases.Proposal order)
        {
            LandscapeCases.Effects first = null;
            HarvestCases.Sources sources = null;
            int animals = -1, closing = -1;
            double paidWood = 0;
            void Inspect(WorldState w, HashSet<int> own, TurnRecord record)
            {
                foreach (var deal in record.Trades)
                {
                    bool buyer = own.Contains(deal.Requester);
                    if (buyer == own.Contains(deal.Responder)) continue;
                    if ((buyer ? deal.Give : deal.Want) == TradeGood.Wood)
                        paidWood += buyer ? deal.GiveQuantity : deal.WantQuantity;
                }
                var step = new LandscapeCases.Effects();
                if (first == null) sources = HarvestCases.Summarize(record, own);
                LandscapeCases.Observe(step, own, record, w);
                closing = w.Herds.Where(h => own.Contains(h.DomesticCamp)).Sum(h => h.Animals);
                if (first != null) return;
                first = step;
                animals = closing;
            }
            var both = LandscapeCases.Run(raw, owner, ai, order, new LandscapeAudit(), partner: Partner, inspect: Inspect);
            if (first == null || animals < 0 || first.imports != 0 || first.deliveries != 0 ||
                both.firstPeople != first.people || both.firstFood != first.food)
                throw new InvalidOperationException("Unmatched first settlement");
            return new { first, animals, closing, paidWood, both, sources };
        }
        return new { ask, native = Run(null), labels = proposals.Select(Run).ToArray() };
    }

    // Keep the original two-decision settlement intact and continue the
    // resolved branch. No reset of labor, herd, standing policy or random state.
    internal static object Extend(byte[] raw, int owner, double ask, LandscapeCases.Proposal[] proposals)
    {
        var ai = AiPlanning.Decide(SaveCodec.Load(raw));
        ElderPlan Partner(WorldState w) => OpportunityCases.Standing(w, Peer(w), TradeGood.Food, ask, true, false);
        object Run(LandscapeCases.Proposal order)
        {
            var path = new List<double[]>();
            WorldState state = null;
            HashSet<int> lineage = null;
            void Capture(WorldState world, HashSet<int> own, TurnRecord report)
            {
                var e = new LandscapeCases.Effects();
                LandscapeCases.Observe(e, own, report, world);
                var animals = world.Herds.Where(h => own.Contains(h.DomesticCamp)).Sum(h => h.Animals);
                path.Add(new[] { e.years, e.people, e.closingFood, animals, e.consumed, e.starvation, e.required,
                    e.food, e.harvest, e.slaughter, e.imports, e.exports, e.deliveries, e.births, e.deaths, e.daughters });
                state = world;
                lineage = own;
            }
            var earlier = LandscapeCases.Run(raw, owner, ai, order, new LandscapeAudit(), partner: Partner, inspect: Capture);
            while (path.Count < 6 && state.Camps.Count > 0)
            {
                var next = LandscapeCases.Native(state);
                Capture(state, lineage, next);
            }
            if (path.Count < 6 && path[^1][1] != 0) throw new InvalidOperationException("Inconsistent terminal population");
            return new { earlier, path };
        }
        return new { ask, native = Run(null), labels = proposals.Select(Run).ToArray() };
    }
}
