using System;
using System.Collections.Generic;
using System.Linq;
using Anthropocene.Simulation;

// Pre-resolution public proposal. 'address' is an index into the accompanying
// public catalog, used for binding only. No template, outcome or rank input.
internal sealed record OpportunityToken(int address, double[] x);
internal sealed record OpportunityAction(ElderPlan plan, List<Order> orders, List<OpportunityToken> tokens);

internal sealed partial class OpportunityMenu
{
    private readonly ElderObservation view;
    private readonly Dictionary<string, ElderEntity> entities;
    private readonly Dictionary<string, int> tiles;
    private readonly Random rng;
    private readonly int camp, n;
    private readonly double years;
    private readonly TradeGood good;
    private readonly Dictionary<string, int> roles;
    private readonly Dictionary<string, int> prices;
    private readonly Dictionary<string, int> work;
    private static readonly string[] Food = { "Farmer", "Herder", "Fisher", "Gatherer" };
    private readonly Dictionary<string, string> specialists;

    private int[] Rows(string family) => Enumerable.Range(0, view.Candidates.Length)
        .Where(i => view.Candidates[i].Family == family).ToArray();
    private string Concept(int i) => entities[view.Candidates[i].Target].Concept;
    private static int Id(string key) => int.Parse(key.Split(':')[1], System.Globalization.CultureInfo.InvariantCulture);
    private int Tile(int i) => tiles[view.Candidates[i].Target];
    private double U(double lo, double hi) => lo + rng.NextDouble() * (hi - lo);
    private T Pick<T>(T[] choices) => choices[rng.Next(choices.Length)];

    internal OpportunityMenu(ElderObservation obs, TradeGood import, Random random)
    {
        view = obs;
        rng = random;
        good = import;
        entities = view.Entities.ToDictionary(e => e.Key);
        var home = view.Entities.Single(e => e.Kind == ElderEntityKind.Settlement);
        camp = Id(home.Key);
        n = (int)home.Fields.Single(f => f.Name == "population").Value;
        years = view.ScheduledDays / view.DaysPerYear;
        tiles = view.Edges.Where(e => e.Kind == ElderRelation.At && e.To.StartsWith("tile:", StringComparison.Ordinal))
            .ToDictionary(e => e.From, e => Id(e.To));
        roles = Rows("assign").ToDictionary(Concept);
        prices = Rows("value").ToDictionary(Concept);
        work = Rows("craft").ToDictionary(Concept);
        foreach (string name in new[] { "WeirConstruction", "CanalConstruction" })
        {
            var choices = Rows(name);
            if (choices.Length > 0) work[name] = Pick(choices);
        }
        specialists = view.Edges.Where(e => e.Kind == ElderRelation.Eligible &&
                entities[e.To].Kind == ElderEntityKind.Activity && entities[e.From].Concept != WorkforceRoles.Craftsperson)
            .ToDictionary(e => entities[e.To].Concept, e => entities[e.From].Concept);
    }

    internal static List<TradeValueSchedule> Terms(Camp c, TradeGood item, double bid, double reserve, bool peer)
    {
        // Close every non-participating curve, including substitutes. The same
        // public exponential family as the learner's value actions.
        var terms = new List<TradeValueSchedule>();
        foreach (TradeGood g in Enum.GetValues<TradeGood>())
        {
            if (g == TradeGood.AnimalFabric) continue; // Cloth shares this curve.
            bool open = bid > 0 && (g == TradeGood.Wood || g == item);
            double scale = g == TradeGood.Wood ? 38 : g == TradeGood.Food ? 1600 : 160;
            terms.Add(new TradeValueSchedule
            {
                Good = g,
                K = 1,
                N = scale,
                Exponential = true,
                V = open ? (g == TradeGood.Wood ? 1 : bid) * Math.Exp(Trade.Held(c, g) / scale) : 0,
                Floor = !open ? 100000 : g == TradeGood.Wood ? (peer ? 100000 : reserve) :
                    peer ? (item == TradeGood.Food ? 350 : 2) : 100000
            });
        }
        return terms;
    }

    private OpportunityAction Quote(Camp c, OpportunityAction basis, double bid, double reserve)
    {
        var p = basis.plan;
        var intent = p.Intent.Copy();
        intent.Labor.TradeValues = Terms(c, good, bid, reserve, false);
        var features = basis.tokens.ToList();
        features.Add(new(prices["Wood"], new[] { bid == 0 ? 0d : 1, bid == 0 ? 0 : reserve }));
        features.Add(new(prices[good.ToString()], new[] { bid }));
        return new(new ElderPlan
        {
            Camp = camp,
            Idle = p.Idle,
            Intent = intent,
            Work = p.Work,
            Grounds = p.Grounds,
            Extraction = p.Extraction
        }, basis.orders, features);
    }

    private OpportunityAction Basis(string[] projects, bool simple)
    {
        var tokens = new List<OpportunityToken>();
        var orders = new List<Order>();
        var jobs = roles.Keys.ToDictionary(k => k, _ => 0);
        var intent = new EconomicIntent { AutomationTurns = 0, Labor = new EconomicLaborPlan() };
        var plan = new ElderPlan { Camp = camp, Intent = intent };
        var production = new List<ElderWork>();
        var extraction = new List<ElderExtraction>();
        foreach (var name in new[] { "CivicFocus", "FissionPolicy", "ImmigrationPolicy" })
        {
            int a = Pick(Rows(name));
            int choice = (int)view.Candidates[a].Fields.Single().Value;
            orders.Add(new Order(Enum.Parse<OrderKind>(name), camp, choice));
            tokens.Add(new(a, new[] { (double)choice }));
        }
        int budget = (int)(n * U(.1, simple ? .25 : .48));
        foreach (var item in projects)
        {
            int a = work[item];
            var row = view.Candidates[a];
            var request = new ElderWork { Good = Enum.Parse<CraftGood>(item), Quantity = U(1, 45) };
            if (row.Family == "CanalConstruction")
            {
                request.Source = Id(row.Route[0]);
                request.Target = Id(row.Target);
                request.Route = row.Route.Skip(1).Select(Id).ToArray();
                request.Quantity = row.Fields.Single().Value * U(.2, 1);
            }
            else if (row.Family == "WeirConstruction")
            {
                request.Target = Id(row.Target);
                request.Quantity = U(.2, 1);
            }
            tokens.Add(new(a, new[] { request.Quantity, (double)production.Count }));
            production.Add(request);
            string role = specialists.GetValueOrDefault(item, "Craftsperson");
            if (!jobs.ContainsKey(role) || (jobs.ContainsKey("Craftsperson") && rng.Next(5) == 0))
                role = "Craftsperson";
            jobs[role] += budget / projects.Length;
        }
        if (!simple)
        {
            int extra = rng.Next(1, 4);
            for (int k = 0; k < extra; k++) jobs[Pick(roles.Keys.ToArray())] += rng.Next(1, 1 + n / 18);
        }
        foreach (var job in Food) jobs[job] += Math.Max(1, (int)(n * U(.01, .055)));
        int discretionary = n - jobs.Values.Sum();
        if (discretionary < 1) throw new InvalidOperationException("No decision margin");
        if (!simple)
        {
            double[] weights = Food.Select(_ => Math.Pow(rng.NextDouble(), 2)).ToArray();
            for (int k = 0; k < Food.Length; k++)
                jobs[Food[k]] += (int)(discretionary * weights[k] / weights.Sum());
        }
        jobs["Farmer"] += n - jobs.Values.Sum();
        intent.Assignments = jobs.Where(j => j.Value > 0)
            .Select(j => new PopulationAssignment { Role = j.Key, Population = j.Value }).ToList();
        double harvest = U(.3, 1);
        int ground = Pick(Rows("fish"));
        plan.Grounds = new[] { new ElderForaging.GroundRequest { Tile = Tile(ground), Effort = 1, HarvestFraction = harvest } };
        tokens.Add(new(ground, new[] { 1d, harvest }));
        if (!simple)
        {
            foreach (int a in Rows("extract").OrderBy(_ => rng.Next()).Take(rng.Next(4)))
            {
                var mat = Enum.Parse<MaterialId>(Concept(a));
                string role = MaterialEconomy.Specialist(mat);
                if (!jobs.TryGetValue(role, out int count) || count == 0) role = "Gatherer";
                double workers = jobs[role] * U(.08, .28);
                if (workers <= 0) continue;
                if (role == "Gatherer") intent.Labor.MaterialGatherers += workers;
                extraction.Add(new ElderExtraction
                {
                    Role = role,
                    Tile = Tile(a),
                    Material = mat,
                    Source = view.Candidates[a].Target.Split('/').Last(),
                    WorkerYears = workers * years
                });
                tokens.Add(new(a, new[] { workers * years, role == "Gatherer" ? 1d : 0 }));
            }
            if (rng.Next(3) == 0)
                plan.Idle = (int)((jobs["Gatherer"] - intent.Labor.MaterialGatherers) * U(0, .85));
            if (rng.Next(2) == 0) intent.Labor.ExpansionFarmers = jobs["Farmer"] * U(.02, .65);
        }
        plan.Work = production.ToArray();
        plan.Extraction = extraction.ToArray();
        intent.Subsistence = new SubsistencePolicy
        {
            Automatic = false,
            FishHomePercent = rng.Next(101),
            PastureHomePercent = rng.Next(101),
            OveruseFish = rng.Next(2) == 1,
            OverusePasture = rng.Next(2) == 1
        };
        intent.ManagedBreedingIntensity = rng.NextDouble();
        intent.HerdTargetSet = !simple && rng.Next(4) == 0;
        if (intent.HerdTargetSet) intent.HerdTarget = rng.Next(4, 80);
        var subsist = intent.Subsistence;
        tokens.Add(new(Rows("Economy").Single(), new double[] { plan.Idle, intent.Labor.ExpansionFarmers,
            intent.ManagedBreedingIntensity, intent.HerdTargetSet ? intent.HerdTarget : 0,
            subsist.FishHomePercent, subsist.PastureHomePercent, subsist.OveruseFish ? 1 : 0, subsist.OverusePasture ? 1 : 0 }));
        int species = rng.Next(4) == 0 ? Pick(Rows("livestock")) : Rows("livestock").Single(i => Concept(i) == "cattle");
        var livestock = new LivestockPolicy
        {
            Automatic = false,
            Species = Concept(species),
            Buy = !simple && rng.Next(2) == 0,
            Sell = !simple && rng.Next(3) == 0,
            UseTraction = rng.Next(2) == 0,
            TargetAnimals = rng.Next(1, 48),
            MaximumSalePercent = rng.Next(5, 41),
            MinimumFoodPerAnimal = U(105, 230),
            MaximumFoodPerAnimal = U(115, 275)
        };
        intent.Livestock = livestock;
        tokens.Add(new(species, new double[] { livestock.Buy ? 1 : 0, livestock.Sell ? 1 : 0,
            livestock.UseTraction ? 1 : 0, livestock.TargetAnimals, livestock.MaximumSalePercent,
            livestock.MinimumFoodPerAnimal, livestock.MaximumFoodPerAnimal }));
        intent.Pasture = new PasturePolicy { Mode = PastureMode.Home };
        if (Rows("pasture").Length > 0 && rng.Next(2) == 0)
        {
            int a = Pick(Rows("pasture"));
            intent.Pasture = new PasturePolicy
            {
                Mode = PastureMode.Destination,
                Destination = Id(view.Candidates[a].Target),
                AwayPercent = rng.Next(10, 81),
                AcceptPaidAccess = rng.Next(2) == 0,
                MaximumFoodPerForage = rng.NextDouble()
            };
            tokens.Add(new(a, new[] { (double)intent.Pasture.AwayPercent, intent.Pasture.AcceptPaidAccess ? 1d : 0, intent.Pasture.MaximumFoodPerForage }));
        }
        intent.Expedition = new ExpeditionPolicy { Mode = ExpeditionMode.Off };
        if (!simple && Rows("expedition").Length > 0 && rng.Next(3) == 0)
        {
            int a = Pick(Rows("expedition"));
            intent.Expedition = new ExpeditionPolicy
            {
                Mode = ExpeditionMode.Target,
                TargetTile = Tile(a),
                TargetMaterial = Enum.Parse<MaterialId>(Concept(a)),
                MaxCrewPercent = rng.Next(5, 26),
                AllowScouting = rng.Next(2) == 0
            };
            tokens.Add(new(a, new double[] { intent.Expedition.MaxCrewPercent, intent.Expedition.AllowScouting ? 1 : 0 }));
        }
        return new(plan, orders, tokens);
    }

    private OpportunityAction Assign(OpportunityAction basis, string shift, int crew)
    {
        var p = basis.plan;
        var intent = p.Intent.Copy();
        var tokens = basis.tokens.ToList();
        foreach (var job in intent.Assignments)
        {
            job.Population += (job.Role == shift ? crew : 0) - (job.Role == "Farmer" ? crew : 0);
            tokens.Add(new(roles[job.Role], new double[] { job.Population }));
        }
        if (intent.Assignments.Sum(j => j.Population) != n) throw new InvalidOperationException("Missing worker");
        return new(new ElderPlan
        {
            Camp = camp,
            Idle = p.Idle,
            Intent = intent,
            Work = p.Work,
            Extraction = p.Extraction,
            Grounds = p.Grounds
        }, basis.orders, tokens);
    }

    private List<OpportunityAction> Grid(Camp home, bool held, string project, bool probe = false, double reserve = 0)
    {
        // The first twelve actions permit controlled pairwise contrasts even
        // inside irregular menus. No coordinates from this grid enter a model.
        var menu = new List<OpportunityAction>();
        var basis = Basis(new[] { project }, true);
        int crew = (int)(n * (held ? U(.28, .41) : U(.07, .27)));
        double[] bids = { 0, probe ? U(.2, .35) : U(.4, 1.6),
            probe ? U(3.2, 4.1) : held ? U(4.5, 6) : U(2, 4.4) };
        foreach (var role in Food)
        {
            var a = Assign(basis, role, crew);
            foreach (double bid in bids) menu.Add(Quote(home, a, bid, reserve));
        }
        return menu;
    }

    internal OpportunityAction[] Matched(Camp home) =>
        Grid(home, true, "HousingMaterial").ToArray();

    internal OpportunityAction[] Rolling(Camp home, bool probe = false)
    {
        double reserve = probe ? Math.Max(0, home.Inventory.Wood - 8) : 0;
        var menu = Grid(home, true, "HousingMaterial", probe, reserve);
        var quotes = menu.Take(3).Select(a => Bid(view, a)).ToArray();
        for (int k = 0; k < 4; k++)
        {
            var projects = work.Keys.OrderBy(_ => rng.Next()).Take(rng.Next(1, 6)).ToArray();
            var a = Assign(Basis(projects, false), "Farmer", 0);
            foreach (double price in quotes) menu.Add(Quote(home, a, price, reserve));
        }
        return menu.ToArray();
    }

    internal static double Bid(ElderObservation view, OpportunityAction a)
        => a.tokens.Single(t => view.Candidates[t.address].Family == "value" && t.x.Length == 1).x[0];

    internal OpportunityAction[] Sample(Camp home, string panel)
    {
        bool held = panel == "frontier" || panel == "fusion";
        var menu = Grid(home, held, Pick(new[] { "FarmTools", "HerdingTools", "FishingTools", "HousingMaterial" }));
        int mixed = held ? rng.Next(15, 24) : rng.Next(7, 15);
        for (int k = 0; k < mixed; k++)
        {
            var projects = work.Keys.OrderBy(_ => rng.Next()).Take(held ? rng.Next(3, 8) : rng.Next(1, 5)).ToArray();
            var a = Assign(Basis(projects, false), "Farmer", 0);
            menu.Add(Quote(home, a, rng.Next(6) == 0 ? 0 : U(.2, 5), rng.Next(2) == 0 ? 0 : U(1, 40)));
        }
        return menu.ToArray();
    }
}
