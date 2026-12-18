using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;
using static OpportunityWorld;

// Opening equipment, animal and technology interventions. Restore a fresh
// world for each bid and staff allocation and rebind by semantic support.
internal static class SkillPairs
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private static readonly string[] Extras = { "no-nets", "no-gear", "no-dairy", "no-animals",
        "no-plough", "no-implements", "locked-weir" };

    internal static void Apply(WorldState w, int variant)
    {
        int mask = variant < 16 ? variant : variant switch
        {
            16 => 13,
            17 => 15,
            18 => 14,
            19 => 15,
            20 => 7,
            21 => 15,
            22 => 11,
            _ => throw new ArgumentException()
        };
        var h = Home(w);
        void Drop(string t)
        {
            if (!h.People.NeolithicTechnologies.Remove(t)) throw new InvalidOperationException("Skill absent");
        }
        if ((mask & 1) == 0) Drop(SubsistenceTechnology.Dairying);
        if ((mask & 2) == 0) Drop(SubsistenceTechnology.Netmaking);
        if ((mask & 4) != 0)
        {
            int tile = Sea(w, h);
            if (!WeirEconomy.Suitable(w, tile)) throw new InvalidOperationException("Unsuitable weir");
            w.Weirs ??= new Dictionary<int, WeirSite>();
            w.Weirs.Add(tile, new WeirSite { Camp = h.Id, Tile = tile, Capacity = .9, LastUpdatedDays = w.Days });
        }
        if ((mask & 8) == 0) Drop(NeolithicTech.Plough);
        if (variant is 16 or 17) h.Inventory.FishingTools = 0;
        if (variant is 18 or 19) w.Herds.RemoveAll(t => t.DomesticCamp == h.Id);
        if (variant is 20 or 21) h.Inventory.FarmTools = 0;
        if (variant == 22) Drop(WeirEconomy.Technology);
    }

    internal static int Emit(string[] args)
    {
        if (args.Length != 2) return 2;
        int n = int.Parse(args[1], CultureInfo.InvariantCulture);
        var rng = OpportunityCases.Stream(83, "controls");
        for (int index = 0; index < n; index++)
        {
            var w = Make(83, index, "fusion", rng);
            var h = Home(w);
            w.Herds.Single(t => t.DomesticCamp == h.Id).Species = "cattle";
            h.Inventory.FarmTools = rng.Next(1, 28);
            h.Inventory.FishingTools = rng.Next(1, 18);
            var root = SaveCodec.Save(w);
            double ask = .4 + 2 * rng.NextDouble();
            var good = index % 2 == 0 ? TradeGood.Food : TradeGood.Cloth;
            var catalog = ElderObservation.Build(SaveCodec.Load(root), 0);
            var choices = new OpportunityMenu(catalog, good, rng).Matched(h);
            for (int variant = 0; variant < 16 + Extras.Length; variant++)
            {
                var world = SaveCodec.Load(root);
                Apply(world, variant);
                var snapshot = SaveCodec.Save(world);
                var view = ElderObservation.Build(SaveCodec.Load(snapshot), 0);
                string Key(ElderCandidate c) => JsonSerializer.Serialize(c, Json);
                var map = Enumerable.Range(0, view.Candidates.Length).ToDictionary(i => Key(view.Candidates[i]));
                var native = OpportunityCases.Period(SaveCodec.Load(snapshot), good, ask, native: true);
                var branches = choices.Select(a => new
                {
                    tokens = a.tokens.Select(x => new OpportunityToken(map[Key(catalog.Candidates[x.address])], x.x)).ToArray(),
                    y = OpportunityCases.Period(SaveCodec.Load(snapshot), good, ask, a)
                }).ToArray();
                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    index,
                    variant,
                    view,
                    good,
                    past = Array.Empty<OpportunityCases.History>(),
                    change = false,
                    native,
                    branches,
                    opposite = (object)null
                }, Json));
            }
        }
        return 0;
    }
}
