using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;
using Proposal = TradeCases.Proposal;

// Four simultaneously controlled settlements. Only the home public observation
// leaves the simulator before a proposal. Private partner types are never labels.
internal static class MarketCases
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private static List<TradeValueSchedule> Prices(double cloth, double material, double scale,
        double keepCloth, double keepMaterial) => new() {
        new TradeValueSchedule { Good = TradeGood.Cloth, V = cloth, N = scale,
            Exponential = true, K = 1, Floor = keepCloth },
        new TradeValueSchedule { Good = TradeGood.HousingMaterial, V = material, N = scale,
            Exponential = true, K = 1, Floor = keepMaterial }
    };

    private static WorldState Root(int seed, int index, int stock, double lean, bool tight)
    {
        var rng = new Random(seed);
        for (int i = 0; i < index * 17; i++) rng.Next();
        var w = FarmHerdCases.Village(seed, .27 + .16*rng.NextDouble(), rng.Next(90,360),
            rng.Next(8,55),rng,out _,out _);
        var home = w.Camps.Single();
        var cfg = w.Config;
        cfg.Civic = new CivicGovernanceSettings { Enabled = true,
            StratificationFeedbackStrength = .2, CooperativeInstitutionsEnabled = true };
        cfg.TradeFoodEnabled = false;
        cfg.TradeExportLabourShare = 0;
        cfg.Players = w.PlayerCount = 4;
        cfg.TradeRange = 8;
        cfg.TradeRequisitionsPerCamp = 3;
        cfg.ContactExpiryTurns = 50;
        cfg.TurnDays = cfg.DaysPerYear;
        cfg.Validate();
        int player = 1;
        foreach (int tile in new[] { w.Map.At(14,8), w.Map.At(11,6), w.Map.At(11,10) })
            w.Camps.Add(new Camp { Id = w.NextId++, Player = player++, Tile = tile,
                IsVillage = true, Population = 80, PlantFood = 10000 });
        Ownership.Bind(w);
        foreach (var a in w.Camps)
        {
            a.StationaryYears = 50;
            a.StationaryTurns = 5;
            a.Technology = Technology.Cultivation;
            a.Technologies[(int)Technology.Cultivation] = true;
            a.People.Progression.Era = Era.Neolithic;
            if (!a.People.HasTech(NeolithicTech.Construction))
                a.People.NeolithicTechnologies.Add(NeolithicTech.Construction);
            a.EconomicLabor = new EconomicLaborPlan { TradeValues = Prices(0,0,40,1000,1000) };
            foreach (var b in w.Camps.Where(b => (a.Player < 2) != (b.Player < 2)))
                ContactKnowledge.MemoryOf(w,a.People).Upsert(b.Id,b.Player,b.Tile,w.Turn,ContactSource.Sighting);
            a.CivicComplexity = .65;
            a.CivicCapital = 20;
            a.People.CivicPrecedents.Add(CivicPrecedents.CeremonialIntegration);
            a.People.CivicPrecedents.Add(CivicPrecedents.CivicOrganization);
            a.Inventory.HousingMaterial = a.Player == 0 ? stock : a.Player == 1 ? 22 : 0;
            a.Inventory.Cloth = a.Player < 2 ? 0 : a.Player == 2 ? (tight ? 11 : 21) : (tight ? 17 : 26);
        }
        home.Inventory.LightHousingUnits = home.Inventory.FarmTools = 0;
        home.CivicStratification = lean;
        home.CivicCapital = rng.Next(3,35);
        return w;
    }

    private static Proposal Peer(Camp c, bool held, bool tight, bool rival)
    {
        // Scripted tendencies. The governance simulation does not set these prices.
        if (c.Player == 1)
            return new Proposal { rule = 2, terms = rival ?
                Prices(held ? 4.5 : 6,1,32,0,tight ? 0 : 9) : Prices(0,0,32,1000,1000) };
        bool communal = c.Player == 2;
        return new Proposal { rule = communal ? 1 : 2, terms = communal ?
            Prices(1,held ? 1.3 : 2,28,0,0) :
            Prices(held ? 2.5 : 3,1,held ? 24 : 36,c.Inventory.Cloth * (held ? .35 : .25),0) };
    }

    private static ElderPlan Plan(Camp c, Proposal p, int step)
    {
        int builders = step == 1 && c.Player == 0 ? new[] {0,24,60}[p.rule] : 0;
        int stewards = p.rule == 2 ? 8 : 0;
        var intent = EconomicIntent.From(c);
        intent.AutomationTurns = 0;
        intent.Labor = new EconomicLaborPlan { TradeValues = p.terms };
        intent.ManagedBreedingIntensity = 0;
        intent.HerdTargetSet = false;
        intent.Assignments = new List<PopulationAssignment>();
        void Add(string role,int n)
        {
            if (n > 0) intent.Assignments.Add(new PopulationAssignment { Role = role, Population = n });
        }
        Add(WorkforceRoles.Farmer,c.Population-builders-stewards);
        Add(WorkforceRoles.Builder,builders);
        Add(WorkforceRoles.Steward,stewards);
        return new ElderPlan { Camp = c.Id, Intent = intent, Work = builders == 0 ?
            Array.Empty<ElderWork>() : new[] { new ElderWork { Good = CraftGood.Housing, Quantity = 50 } } };
    }

    private static object Branch(WorldState w, Proposal request, bool held, bool tight, bool rival)
    {
        if (request.rule < 0 || request.rule > 2 || request.terms.Any(t =>
            t.Good != TradeGood.Cloth && t.Good != TradeGood.HousingMaterial))
            throw new InvalidOperationException("Unknown intervention");
        var home = w.Camps.Single(c => c.Player == 0);
        double opening = home.Inventory.HousingMaterial;
        var policies = w.Camps.ToDictionary(c => c.Player, c =>
            c.Player == 0 ? request : Peer(c,held,tight,rival));
        for (int step = 0; step < 2; step++)
        {
            var orders = w.Camps.ToDictionary(c => c.Player,c => new List<Order> {
                new Order(OrderKind.CivicFocus,c.Id,target:policies[c.Player].rule) });
            var plans = w.Camps.ToDictionary(c => c.Player,c => new[] { Plan(c,policies[c.Player],step) });
            var prepared = ElderDecision.Prepare(w,orders,plans);
            var record = new TurnResolver().Resolve(w,prepared);
            if (w.Camps.Count != 4 || record.Duration != w.Config.TurnDays || prepared.AutomatedCamps.Any())
                throw new InvalidOperationException("Changed market");
            var receipts = ElderDecision.Receipts(prepared,record,plans.Keys);
            foreach (var c in w.Camps)
            {
                var receipt = receipts[c.Player].Single();
                var accepted = receipt.Accepted;
                var p = policies[c.Player];
                if (receipt.Idle != 0 || (int)c.CivicFocus != p.rule ||
                    !accepted.Assignments.Select(a => (a.Role,a.Population)).OrderBy(a => a.Role)
                    .SequenceEqual(plans[c.Player][0].Intent.Assignments.Select(a => (a.Role,a.Population)).OrderBy(a => a.Role)) ||
                    !(accepted.Labor.TradeValues ?? new List<TradeValueSchedule>())
                    .Select(t => (t.Good,t.V,t.N,t.K,t.Floor,t.Exponential))
                    .SequenceEqual(p.terms.Select(t => (t.Good,t.V,t.N,t.K,t.Floor,t.Exponential))))
                    throw new InvalidOperationException("Changed request");
            }
            if (step == 0)
            {
                if (record.Trades.Any() || home.Inventory.HousingMaterial != opening)
                    throw new InvalidOperationException("Changed before settlement");
                continue;
            }
            double housing = receipts[0].Single().Work.Sum(x => x.Output);
            double imports = 0, exports = 0, competing = 0;
            var legs = new List<double[]>();
            foreach (var t in record.Trades)
            {
                bool wants = t.Want == TradeGood.Cloth;
                if ((wants ? t.Give : t.Want) != TradeGood.HousingMaterial ||
                    (wants ? t.Want : t.Give) != TradeGood.Cloth)
                    throw new InvalidOperationException("Unexpected barter");
                int buyer = wants ? t.Requester : t.Responder;
                double cloth = wants ? t.WantQuantity : t.GiveQuantity;
                double material = wants ? t.GiveQuantity : t.WantQuantity;
                if (buyer != home.Id)
                {
                    if (buyer != w.Camps.Single(c => c.Player == 1).Id)
                        throw new InvalidOperationException("Reversed exchange");
                    competing += cloth;
                    continue;
                }
                imports += cloth;
                exports += material;
                int seller = wants ? t.Responder : t.Requester;
                legs.Add(new[] { (double)w.Camps.Single(c => c.Id == seller).Player, cloth, material });
            }
            double left = home.Inventory.HousingMaterial;
            if (Math.Abs(opening - exports - housing - left) > 1e-6)
                throw new InvalidOperationException($"Material imbalance {opening} {exports} {housing} {left}");
            return new { imports, exports, housing, left, cloth = home.Inventory.Cloth,
                food = record.Demographics.Single(d => d.Camp == home.Id).FoodReceived,
                stratification = home.CivicStratification, legs, competing };
        }
        throw new InvalidOperationException();
    }

    public static int Emit(int seed, string mode)
    {
        if (seed != 73 && seed != 79 && seed != 83) return 2;
        if (mode != "--market-views" && mode != "--market-execute" && mode != "--market-alone") return 2;
        int index = 0;
        foreach (int stock in seed == 83 ? new[] {14,20,28,36} : new[] {12,18,26,38})
        foreach (double lean in seed == 83 ? new[] {-.4,0,.4} : new[] {-.65,0,.65})
        {
            foreach (bool tight in new[] {false,true})
            {
                var snapshot = SaveCodec.Save(Root(seed,index,stock,lean,tight));
                if (mode == "--market-views")
                {
                    Console.WriteLine(JsonSerializer.Serialize(ElderObservation.Build(SaveCodec.Load(snapshot),0),Json));
                    continue;
                }
                var line = Console.ReadLine();
                if (line == null) return 2;
                var plans = JsonSerializer.Deserialize<Proposal[]>(line,Json);
                var results = plans.Select(p => Branch(SaveCodec.Load(snapshot),p,seed == 83,tight,
                    mode != "--market-alone")).ToArray();
                Console.WriteLine(JsonSerializer.Serialize(results,Json));
            }
            index++;
        }
        return 0;
    }
}
