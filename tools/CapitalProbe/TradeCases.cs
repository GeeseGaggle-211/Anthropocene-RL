using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;

internal static class TradeCases
{
    public sealed class Proposal
    {
        public int rule;
        public List<TradeValueSchedule> terms;
    }

    private static readonly TradeGood[] Goods = { TradeGood.Cloth, TradeGood.HousingMaterial };
    private static double[] Stock(Camp c) => new[] { c.Inventory.Cloth, c.Inventory.HousingMaterial };
    private static List<TradeValueSchedule> Offer(Camp c, int mode)
    {
        if (mode == 0) return new List<TradeValueSchedule>();
        return Goods.Select((g, i) => new TradeValueSchedule {
            Good = g, Exponential = true, K = 1, N = 120,
            V = Stock(c)[i] == 0 ? (mode == 2 ? 2 : 5) : 1,
            Floor = Stock(c)[i] * (mode == 1 ? 1 : mode == 2 ? .6 : 0)
        }).ToList();
    }

    private static object Branch(WorldState w, Proposal p)
    {
        var c = w.Camps.Single(c => c.Player == 0);
        var peer = w.Camps.Single(c => c.Player == 1);
        var partner = Offer(peer, 3);
        if (p.rule < 0 || p.rule > 2 || p.terms.Any(t => !Goods.Contains(t.Good)))
            throw new InvalidOperationException("Unknown intervention");
        object first = null;
        for (int step = 0; step < 2; step++)
        {
            ElderPlan Plan(Camp camp, List<TradeValueSchedule> terms, int rule)
            {
                int n = camp.Population;
                int care = rule == 0 ? 0 : (w.Herds.Where(h => h.DomesticCamp == camp.Id).Sum(h => h.Animals)+1)/2;
                int service = rule == 2 ? (int)Math.Ceiling(.07*n) : 0;
                var intent = EconomicIntent.From(camp);
                intent.AutomationTurns = 0;
                intent.Labor = new EconomicLaborPlan { TradeValues = terms,
                    ExpansionFarmers = rule == 2 ? n/6 : 0 };
                intent.ManagedBreedingIntensity = 0;
                intent.HerdTargetSet = false;
                intent.Assignments = new List<PopulationAssignment> {
                    new PopulationAssignment { Role = WorkforceRoles.Farmer, Population = n-care-service }
                };
                if (care > 0) intent.Assignments.Add(new PopulationAssignment { Role = WorkforceRoles.Herder, Population = care });
                if (service > 0) intent.Assignments.Add(new PopulationAssignment { Role = WorkforceRoles.Steward, Population = service });
                return new ElderPlan { Camp = camp.Id, Intent = intent };
            }
            var policies = new List<Order> {
                new Order(OrderKind.CivicFocus, c.Id, target: p.rule),
                new Order(OrderKind.ImmigrationPolicy, c.Id, target: p.rule),
                new Order(OrderKind.FissionPolicy, c.Id, target: p.rule == 0 ? 0 : 3-p.rule)
            };
            var orders = new Dictionary<int,ElderPlan[]> {
                [0] = new[] { Plan(c,p.terms,p.rule) }, [1] = new[] { Plan(peer,partner,0) }
            };
            var prepared = ElderDecision.Prepare(w, new Dictionary<int,List<Order>> { [0] = policies }, orders);
            var record = new TurnResolver().Resolve(w, prepared);
            foreach (int player in new[] {0,1})
            {
                var receipt = ElderDecision.Receipt(prepared,record,player).Single();
                var terms = receipt.Accepted.Labor.TradeValues ?? new List<TradeValueSchedule>();
                if (!terms.Select(t => (t.Good,t.V,t.N,t.Floor,t.K,t.Exponential))
                        .SequenceEqual((player == 0 ? p.terms : partner).Select(t => (t.Good,t.V,t.N,t.Floor,t.K,t.Exponential))) ||
                    receipt.Idle != 0 || prepared.AutomatedCamps.Contains(orders[player][0].Camp) ||
                    !receipt.Accepted.Assignments.Select(a => (a.Role,a.Population)).OrderBy(a => a.Role)
                        .SequenceEqual(orders[player][0].Intent.Assignments.Select(a => (a.Role,a.Population)).OrderBy(a => a.Role)))
                    throw new InvalidOperationException("Changed trade intervention");
            }
            if (w.Camps.Count != 2 || (int)c.CivicFocus != p.rule ||
                (int)c.ImmigrationPolicy != p.rule || (int)c.FissionPolicy != (p.rule == 0 ? 0 : 3-p.rule) ||
                record.Duration != w.Config.TurnDays)
                throw new InvalidOperationException("Changed settlement");
            if (step == 0)
            {
                if (record.Trades.Count != 0) throw new InvalidOperationException("Unexpected opening exchange");
                first = Stock(c);
                continue;
            }
            double[] net = new double[2];
            foreach (var t in record.Trades)
            {
                if (!Goods.Contains(t.Want) || !Goods.Contains(t.Give)) throw new InvalidOperationException($"{t.Want} vs {t.Give}");
                int sign = t.Requester == c.Id ? 1 : -1;
                net[Array.IndexOf(Goods,t.Want)] += sign*t.WantQuantity;
                net[Array.IndexOf(Goods,t.Give)] -= sign*t.GiveQuantity;
            }
            return new { action = p, first, net, stock = Stock(c), trades = record.Trades.Count,
                stratification = c.CivicStratification, coverage = CivicGovernance.CivicCoverage(w,c),
                population = c.Population };
        }
        throw new InvalidOperationException();
    }

    public static int Emit(int seed, bool live)
    {
        if ((seed != 73 && seed != 79 && seed != 83) || (live && seed != 83)) return 2;
        var json = new JsonSerializerOptions { IncludeFields = true };
        int root = 0;
        foreach (bool cloth in new[] {false,true})
        foreach (int amount in seed == 83 ? new[]{100,180,260,340} : new[]{60,140,220,380})
        foreach (double lean in seed == 83 ? new[]{-.4,.4} : new[]{-.65,.65})
        foreach (int other in new[]{90,260})
        {
            // Scarce and abundant partners must be indistinguishable at publication.
            var rng = new Random(seed);
            for (int i = 0; i < root / 2 * 17; i++) rng.Next();
            root++;
            var w = FarmHerdCases.Village(seed, .27+.16*rng.NextDouble(), rng.Next(90,360),
                rng.Next(8,55), rng,out _,out _);
            var c = w.Camps.Single();
            w.Config.Civic = new CivicGovernanceSettings { Enabled = true,
                StratificationFeedbackStrength = .2, CooperativeInstitutionsEnabled = true };
            w.Config.TradeFoodEnabled = false;
            w.Config.TradeExportLabourShare = 0;
            w.Config.Players = w.PlayerCount = 2;
            w.Config.TradeRange = 6;
            w.Config.ContactExpiryTurns = 50;
            w.Config.TurnDays = w.Config.DaysPerYear;
            w.Config.Validate();
            var peer = new Camp { Id = w.NextId++, Player = 1, Tile = w.Map.At(11,8), IsVillage = true,
                Population = 160, PlantFood = 10000 };
            w.Camps.Add(peer);
            Ownership.Bind(w);
            foreach (var a in w.Camps)
            {
                a.StationaryYears = 50;
                a.StationaryTurns = 5;
                a.Technology = Technology.Cultivation;
                a.Technologies[(int)Technology.Cultivation] = true;
                a.People.Progression.Era = Era.Neolithic;
                a.People.NeolithicTechnologies.Add(NeolithicTech.Construction);
                a.EconomicLabor = new EconomicLaborPlan { TradeValues = Goods.Select(g =>
                    new TradeValueSchedule { Good = g, Exponential = true, V = 0, N = 120, K = 1, Floor = 1000 }).ToList() };
                var b = a == c ? peer : c;
                ContactKnowledge.MemoryOf(w,a.People).Upsert(b.Id,b.Player,b.Tile,w.Turn,ContactSource.Sighting);
            }
            c.CivicStratification = lean;
            c.CivicComplexity = .65;
            c.CivicCapital = rng.Next(3,35);
            c.People.CivicPrecedents.Add(CivicPrecedents.CeremonialIntegration);
            c.People.CivicPrecedents.Add(CivicPrecedents.CivicOrganization);
            c.Inventory.LightHousingUnits = c.Inventory.FarmTools = 0;
            c.Inventory.Cloth = cloth ? amount : 0;
            c.Inventory.HousingMaterial = cloth ? 0 : amount;
            peer.Inventory.Cloth = cloth ? 0 : other;
            peer.Inventory.HousingMaterial = cloth ? other : 0;
            var snapshot = SaveCodec.Save(w);
            var view = ElderObservation.Build(SaveCodec.Load(snapshot),0);
            var plans = live ? JsonSerializer.Deserialize<Proposal[]>(Console.ReadLine(),json) :
                (from rule in Enumerable.Range(0,3) from mode in Enumerable.Range(0,4)
                 select new Proposal {rule=rule,terms=Offer(c,mode)}).ToArray();
            var branches = plans.Select(p => Branch(SaveCodec.Load(snapshot),p)).ToArray();
            Console.WriteLine(JsonSerializer.Serialize(new {view,branches},json));
        }
        return 0;
    }
}
