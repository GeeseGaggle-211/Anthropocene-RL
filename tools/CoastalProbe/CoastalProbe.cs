using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;

// PR #69 only. This is not the Direct Elder simulator or its control protocol.
// No branch imports snapshots, model weights or engine source from the other.
internal static class CoastalProbe
{
    private static readonly string[] Skills = {
        NeolithicTech.Sailing, NeolithicTech.FoodPreservation, SubsistenceTechnology.Netmaking
    };

    internal static WorldState Coast(int seed, Random rng)
    {
        var w = FishingEconomyChecks.Fixture(rng.Next(42, 115));
        var c = w.Camps.Single();
        w.Seed = seed;
        w.Config.VisionRadius = 2;
        w.Config.NeolithicSailingEnabled = true;
        w.Config.Subsistence = new SubsistenceSettings { EfficientNetCrafting = true };
        w.Config.Preservation = new FoodPreservationSettings();
        w.Config.TradeEnabled = w.Config.FissionEnabled = w.Config.ImmigrationEnabled = false;
        w.Config.TurnDays = seed == 83 ? 150 : rng.Next(2) == 0 ? 90 : 180;
        c.IsVillage = true;
        c.StationaryYears = 40;
        c.StationaryTurns = 4;
        c.People.Progression.Era = Era.Neolithic;
        c.People.NeolithicTechnologies.AddRange(new[] { NeolithicTech.Weaving, NeolithicTech.Pottery });
        c.Inventory.Pots = rng.Next(3) == 0 ? 0 : rng.Next(1, 20);
        c.Inventory.FishingTools = rng.Next(3) == 0 ? 0 : rng.Next(1, 6);
        c.Inventory.HandTools = c.Inventory.Wood = c.Inventory.Stone = c.Inventory.Clay = 150;
        c.CraftingPriorities.Cloth = 10;
        c.PlantFood = rng.Next(12, 300);
        foreach (string skill in Skills) c.People.CraftExperience[skill] =
            w.Config.Neolithic.CraftMasteryThreshold - (rng.Next(3) == 0 ? .01 : 120);
        int places = rng.Next(1, 4);
        int land = rng.Next(1, 62);
        foreach (int id in w.Map.Radius(c.Tile, 1))
        {
            var t = w.Tiles[id];
            t.Food = land;
            for (int s = 0; s < 4; s++) t.Seasons[s].MaxFood = land;
        }
        for (int d = 1; d <= 5; d++)
        {
            int id = w.Map.At(10 + d, 8);
            var tile = w.Tiles[id];
            tile.Environment = d == 5 ? EnvironmentKind.Ocean : EnvironmentKind.Shallows;
            tile.Terrain = d == 5 ? Terrain.Ocean : Terrain.Shallows;
            tile.ElevationLevel = 0;
            tile.WaterBody = WaterKind.Saltwater;
            tile.Freshwater = 0;
            tile.FreshwaterSource = FreshwaterSource.None;
            int stock = d <= 3 && d > places ? 1 : d == 5 ? rng.Next(180, 1800) : rng.Next(1, 180);
            tile.Food = stock;
            tile.PotentialFood = stock * 2;
            for (int s = 0; s < 4; s++) tile.Seasons[s] = new SeasonData
            {
                MaxFood = stock,
                MaxPotentialFood = stock * 2,
                Temperature = 18,
                BiomassRecoveryPerDay = .02f
            };
            c.People.Memory.Explored.Add(id, w.Turn);
        }
        w.Hunters.Add(new Hunter { Id = w.NextId++, Player = c.Player, SocietyId = c.SocietyId, SourceCamp = c.Id, Tile = w.Map.At(14, 8), Population = 1 });
        Ownership.Bind(w);
        w.Config.Validate();
        return w;
    }

    private static object Run(byte[] save, int fishers, int weavers, bool automatic = false)
    {
        var w = SaveCodec.Load(save);
        var c = w.Camps.Single();
        var orders = new Dictionary<int, List<Order>> { [c.Player] = new List<Order>() };
        var old = Skills.Select(c.People.HasTech).ToArray();
        if (automatic) c.EconomyAutomationTurns = -1;
        else
        {
            var intent = EconomicIntent.From(c);
            intent.AutomationTurns = 0;
            intent.Assignments.Clear();
            void Staff(string role, int n)
            {
                if (n > 0) intent.Assignments.Add(new PopulationAssignment { Role = role, Population = n });
            }
            Staff("Fisher", fishers);
            Staff("Weaver", weavers);
            Staff("Gatherer", c.Population - fishers - weavers);
            orders[c.Player].Add(new Order(OrderKind.Economy, c.Id) { Economy = intent });
        }
        var prepared = TurnPlanner.Prepare(w, orders);
        if (prepared.Rejections.Any() || prepared.AutomatedCamps.Contains(c.Id) != automatic)
            throw new InvalidOperationException("Rejected or automated explicit choice");
        if (!automatic)
        {
            var labor = prepared.Orders.Single(o => o.Kind == OrderKind.Economy).Economy.Assignments;
            int Count(string role) => labor.Where(a => a.Role == role).Sum(a => a.Population);
            if (Count("Fisher") != fishers || Count("Weaver") != weavers ||
                Count("Gatherer") != c.Population - fishers - weavers)
                throw new InvalidOperationException("Reassigned coastal staff");
        }
        var record = new TurnResolver().Resolve(w, prepared);
        var d = record.Demographics.Single();
        double offshore = record.Transfers.Where(t => t.Kind == "FisheryHarvest" && w.Tiles[t.Tile].Environment == EnvironmentKind.Ocean).Sum(t => t.Food);
        if (!old[0] && offshore > 0) throw new InvalidOperationException("Early offshore harvest");
        return new
        {
            fishers,
            weavers,
            d.FoodReceived,
            d.FishFood,
            d.TerrestrialFood,
            offshore,
            closing = c.Food,
            cloth = record.Production.Where(p => p.Good == CraftGood.Cloth).Sum(p => p.Output),
            learned = Skills.Select((k, j) => !old[j] && c.People.HasTech(k)).ToArray()
        };
    }

    public static int Main(string[] args)
    {
        if (args.Length > 0 && args[0] is "--market" or "--supplier") return CoastalMarkets.Emit(args);
        if (args.Length != 1) return 2;
        if (args[0] == "--checks")
        {
            SailingChecks.Run();
            FoodPreservationChecks.Run();
            return 0;
        }
        int seed = int.Parse(args[0], CultureInfo.InvariantCulture);
        if (seed != 73 && seed != 79 && seed != 83) return 2;
        var rng = new Random(seed);
        for (int i = 0; i < 48; i++)
        {
            var root = SaveCodec.Save(Coast(seed, rng));
            for (int mask = 0; mask < (seed == 83 ? 8 : 7); mask++)
            {
                var w = SaveCodec.Load(root);
                var c = w.Camps.Single();
                for (int k = 0; k < 3; k++)
                    if ((mask & (1 << k)) != 0) c.People.NeolithicTechnologies.Add(Skills[k]);
                var frozen = SaveCodec.Save(w);
                var publicView = new AgentObservationBuilder().Build(w, c.Player, recommendEconomy: false, includeCandidateForecasts: false);
                var home = publicView.Settlements.Single();
                var pots = new ElderObservationBuilder().Build(w, c.Id, false).Commodities.Single(g => g.Key == "Pots").Stock;
                var skills = Skills.Select(t => home.Technologies.Contains(t)).ToArray();
                var sites = publicView.FishingGrounds.Where(g => g.Visible).Select(g => new
                {
                    ocean = g.WaterEnvironment == EnvironmentKind.Ocean,
                    dist = w.Map.Distance(home.Tile, g.Tile),
                    g.AccessibleFood,
                    g.Biomass,
                    g.Productivity,
                    g.Condition
                }).ToArray();
                var land = publicView.Tiles.Values.Where(t => t.Land && w.Map.Distance(t.Id, home.Tile) <= 1).Average(t => t.Food);
                var view = new
                {
                    home.Population,
                    home.FishingTools,
                    pots,
                    publicView.FoodCondition,
                    land,
                    skills,
                    sites,
                    years = w.Config.TurnDays / w.Config.DaysPerYear
                };
                var allocations = seed == 83 ? new[] { 0, .12, .31, .55, .82 } : new[] { 0, .2, .4, .65, .9 };
                var branches = (from f in allocations
                                from weaver in new[] { 0, 3 }
                                select Run(frozen, (int)(f * home.Population), weaver)).ToArray();
                Console.WriteLine(JsonSerializer.Serialize(new { i, view, branches, native = Run(frozen, 0, 0, true) }));
            }
        }
        return 0;
    }
}
