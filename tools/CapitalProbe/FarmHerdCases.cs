using System;
using System.Linq;
using System.Collections.Generic;
using System.Text.Json;
using Anthropocene.Simulation;

internal static class FarmHerdCases
{
    private static void SetCapacity(Tile tile, int capacity)
    {
        tile.PotentialFood = capacity;
        for (int s = 0; s < tile.Seasons.Length; s++)
        {
            tile.Seasons[s].MaxFood = tile.Cultivated ? capacity * .05f : 0;
            tile.Seasons[s].MaxPotentialFood = capacity;
        }
    }

    internal static WorldState Village(int seed, double q, int land, int animals, Random rng, out int[] sites, out int lush)
    {
        var w = Scenarios.Village(seed);
        var c = w.Camps.Single();
        var cfg = w.Config;
        cfg.Neolithic.CultivationMarginalEffortMultiplierPerTenth = 16;
        cfg.Pastures = new PastureSettings();
        cfg.Subsistence = new SubsistenceSettings();
        cfg.TradeEnabled = cfg.TradeFoodEnabled = true;
        cfg.AnnualLandFoodEnabled = true;
        cfg.TurnDays = 10 * cfg.DaysPerYear;
        cfg.FissionEnabled = cfg.ImmigrationEnabled = false;
        cfg.Validate();
        c.Population = 160;
        c.PlantFood = 6000;
        c.PasturePolicy = new PasturePolicy { Mode = PastureMode.Home };
        c.People.Technologies[(int)Technology.AnimalHusbandry] = true;
        c.Inventory.FarmTools = 1000;
        c.Inventory.LightHousingUnits = c.Inventory.Cloth = 1000;
        w.Herds.Add(new Herd { Id = w.NextId++, DomesticCamp = c.Id, OwnerSociety = c.SocietyId,
            Tile = c.Tile, Species = "goat", Animals = animals });
        // Two equivalent ring-two corners, each with one neighbor in the farm footprint.
        int Corner(int direction) => w.Map.Neighbor(w.Map.Neighbor(c.Tile, direction), direction);
        int a = rng.Next(6);
        sites = new[] { Corner(a), Corner((a + 3) % 6) };
        lush = rng.Next(2);
        int patch = sites[lush];
        // Vary unrelated public accounts independently of the paired interventions.
        c.Inventory.Clay = rng.Next(100);
        c.Inventory.Wood = rng.Next(100);
        c.Inventory.Stone = rng.Next(100);
        foreach (var t in w.Tiles)
        {
            int capacity = t.Cultivated ? land : w.Map.Distance(patch, t.Id) <= 1 &&
                w.Map.Distance(c.Tile, t.Id) == 2 ? 500 : 0;
            t.Food = 0;
            t.CultivationOperatingFraction = t.Cultivated ? 1 : 0;
            SetCapacity(t, capacity);
            t.Freshwater = 10000;
            for (int s = 0; s < t.Seasons.Length; s++)
            {
                t.Seasons[s].MaxFreshwater = 10000;
                t.Seasons[s].FoodRecoveryPerDay = .004f;
            }
            if (!t.Cultivated) continue;
            t.Cultivation = (float)q;
            t.CultivationCapital = Math.Pow(q / cfg.ReferenceIntensity, 2);
        }
        return w;
    }

    private static object Branch(WorldState w, int extra, int expansion, int herding, int site,
        List<object> prior = null)
    {
        var trace = new List<object>();
        for (int step = 0; step < (prior == null ? 3 : 1); step++)
        {
            var c = w.Camps.Single();
            int n = c.Population;
            const int baseCrew = 3, operating = 110;
            bool away = site >= 0;
            var intent = EconomicIntent.From(c);
            intent.AutomationTurns = 0;
            intent.Pasture = new PasturePolicy { Mode = away ? PastureMode.Destination : PastureMode.Home,
                Destination = away ? site : -1, AwayPercent = 80 };
            intent.ManagedBreedingIntensity = 0;
            intent.HerdTargetSet = false;
            intent.Labor = new EconomicLaborPlan { ExpansionFarmers = expansion };
            intent.Assignments = new List<PopulationAssignment> {
                new PopulationAssignment { Role = WorkforceRoles.Farmer, Population = operating + extra - herding },
                new PopulationAssignment { Role = WorkforceRoles.Herder, Population = baseCrew + herding }
            };
            var plan = new ElderPlan { Camp = c.Id, Intent = intent, Idle = n - operating - extra - baseCrew };
            var prepared = ElderDecision.Prepare(w, new Dictionary<int, List<Order>>(),
                new Dictionary<int, ElderPlan[]> { [c.Player] = new[] { plan } });
            var record = new TurnResolver().Resolve(w, prepared);
            var receipt = ElderDecision.Receipt(prepared, record, c.Player).Single();
            var accepted = receipt.Accepted;
            if (receipt.Idle != plan.Idle || receipt.FoodGatherersBeforeExpedition != 0 ||
                accepted.Labor.ExpansionFarmers != expansion || accepted.Pasture.Stamp != intent.Pasture.Stamp ||
                accepted.Assignments.Single(x => x.Role == WorkforceRoles.Farmer).Population != operating + extra - herding ||
                accepted.Assignments.Single(x => x.Role == WorkforceRoles.Herder).Population != baseCrew + herding ||
                record.Duration != w.Config.TurnDays)
                throw new InvalidOperationException("Unexpected change to paired intervention");
            var d = record.Demographics.Single();
            if (Math.Abs(d.FoodReceived - d.TerrestrialFood - d.AnimalFood) > 1e-6 ||
                record.Transfers.Any(t => t.Kind == "Gathering" && t.Food > 0))
                throw new InvalidOperationException("Unexpected food channel");
            // Experimental owner-only receipt from a completed warmup year.
            // This list is never passed to a scored continuation.
            prior?.Add(new {
                farmers = operating + extra - herding - expansion,
                herders = baseCrew + herding, crop = d.TerrestrialFood, animal = d.AnimalFood,
                nutrition = record.ManagedHerds.Single().Nutrition,
                forage = record.Transfers.Where(t => t.Kind == "Herd" &&
                    w.Map.Distance(c.Tile, t.Tile) > 1).Sum(t => t.PotentialFood)
            });
            trace.Add(new { n, crop = d.TerrestrialFood, animal = d.AnimalFood, food = d.FoodReceived,
                q = CultivationEconomy.Footprint(w, c).Average(i => w.Tiles[i].Cultivation),
                herd = w.Herds.Sum(h => h.Animals),
                forage = record.Transfers.Where(t => t.Kind == "Herd" && w.Map.Distance(c.Tile, t.Tile) > 1)
                    .Sum(t => t.PotentialFood) });
        }
        return trace;
    }

    // Unrestricted automatic planner. Its action set can exceed the eight
    // scored plans, so compare absolute returns separately from menu regret.
    private static double Automatic(WorldState w, List<object> audit)
    {
        double food = 0;
        for (int i = 0; i < 3; i++)
        {
            var c = w.Camps.SingleOrDefault();
            if (c == null || c.Population <= 0) break;
            c.EconomyAutomationTurns = -1;
            int population = c.Population;
            var execution = new PhaseExecution();
            var plan = TurnPlanner.Prepare(w, new Dictionary<int, List<Order>>(), null, execution);
            if (!plan.AutomatedCamps.Contains(c.Id))
                throw new InvalidOperationException("Expected the native automatic planner");
            var intent = plan.Orders.Single(o => o.Kind == OrderKind.Economy && o.Entity == c.Id).Economy;
            int Workers(string role) => intent.Assignments.Where(a => a.Role == role).Sum(a => a.Population);
            var record = new TurnResolver(execution).Resolve(w, plan);
            var d = record.Demographics.Single();
            audit.Add(new {
                population, farmers = Workers(WorkforceRoles.Farmer), herders = Workers(WorkforceRoles.Herder),
                expansion = intent.Labor?.ExpansionFarmers ?? 0,
                terrestrial = d.TerrestrialFood, products = d.AnimalFood,
                slaughter = d.SlaughterFood, received = d.FoodReceived
            });
            if (record.Duration != w.Config.TurnDays)
                throw new InvalidOperationException("Automatic horizon changed");
            food += record.Demographics.Sum(d => d.FoodReceived);
        }
        return food;
    }

    public static int Emit(int seed, bool sweep = false, bool transfer = false,
        WorkforceCases workforce = null)
    {
        if (seed != 73 && seed != 79 && seed != 83) return 2;
        var rng = new Random(seed);
        if (transfer) rng.Next(); // Offset the draws from the earlier panel.
        int index = 0;
        var json = new JsonSerializerOptions { IncludeFields = true };
        foreach (double q in seed == 83 ? new[] { .28, .4, .4, .45 } : new[] { .24, .32, .38, .43 })
        foreach (var (low, high) in new[] { (1, 4), (90, 161), (195, 261), (300, 421) })
        foreach (int animals in seed == 83 ? new[] { 6, 10, 20, 32, 54 } : new[] { 6, 14, 18, 28, 60 })
        {
            int land = rng.Next(low, high);
            int extra = rng.Next(2) == 0 ? 8 : 12;
            var w = Village(seed, q, land, animals, rng, out int[] sites, out int lush);
            var prior = new List<object>();
            if (transfer)
            {
                // Two realized years precede every decision, including the
                // automatic baseline. First request A, then return home.
                w.Config.TurnDays = w.Config.DaysPerYear;
                Branch(w, 0, 0, 0, sites[0], prior);
                Branch(w, 12, 0, 0, -1, prior);
                w.Config.TurnDays = 10 * w.Config.DaysPerYear;
            }
            if (workforce != null)
            {
                workforce.Add(w, seed);
                continue;
            }
            // Post-hoc sensitivity check anchored on held root 23. Change only
            // the capacity and opening biomass of its seven existing fields.
            if (sweep && index++ != 23) continue;
            foreach (int capacity in sweep ? new[] {1, 3, 20, 100, 180, 210, 245, 270, 300, 380} : new[] {land})
            {
                if (sweep)
                    foreach (var t in w.Tiles.Where(t => t.Cultivated)) SetCapacity(t, capacity);
                var save = SaveCodec.Save(w);
                object Run(int expansion, int herding, int site = -1) =>
                    Branch(SaveCodec.Load(save), extra, expansion, herding, site);
                var branches = new[] {
                    Run(extra, 0), Run(extra / 2, 0), Run(0, 0), Run(0, extra),
                    Run(0, extra, sites[0]), Run(0, extra, sites[1]),
                    Run(extra, 0, sites[0]), Run(extra, 0, sites[1])
                };
                var view = ElderObservation.Build(SaveCodec.Load(save), 0);
                if (transfer)
                {
                    var audit = new List<object>();
                    double automatic = Automatic(SaveCodec.Load(save), audit);
                    Console.WriteLine(JsonSerializer.Serialize(new { extra, sites, view, prior,
                        branches, automatic, audit }, json));
                }
                else
                    Console.WriteLine(JsonSerializer.Serialize(new { q, land = capacity, animals, extra,
                        sites, lush, view, branches }, json));
            }
        }
        workforce?.Finish();
        return 0;
    }
}
