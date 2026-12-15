using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;

// Three resource heuristics crossed with institutional orders from one snapshot.
// Use named policy coordinates, never a hidden environmental score.
internal static class CivicCases
{
    private static object Branch(WorldState w, CivicFocus focus, ImmigrationPolicy admission,
        FissionPolicy fission, int rule)
    {
        var c = w.Camps.Single();
        int n = c.Population;
        int goats = w.Herds.Single().Animals;
        int care = rule == 0 ? 0 : (goats + 1) / 2;
        int service = rule == 2 ? (int)Math.Ceiling(n * .07) : 0;
        int build = rule == 2 ? n / 6 : 0;
        if (rule == 3)
        {
            // A fourth rule trades some herd care and expansion for modest
            // administration, varying with the village's public complexity.
            service = (int)Math.Ceiling(n * c.CivicComplexity * .04);
            care = (goats + 3) / 4;
            build = n / 12;
        }
        var labor = new Dictionary<string,int> {
            [WorkforceRoles.Farmer] = n - service - care,
            [WorkforceRoles.Herder] = care, [WorkforceRoles.Steward] = service
        };
        var intent = EconomicIntent.From(c);
        intent.AutomationTurns = 0;
        intent.Labor = new EconomicLaborPlan { ExpansionFarmers = build };
        intent.Assignments = labor.Where(p => p.Value > 0)
            .Select(p => new PopulationAssignment { Role = p.Key, Population = p.Value }).ToList();
        intent.ManagedBreedingIntensity = 0;
        intent.HerdTargetSet = false;
        var policies = new List<Order> {
            new Order(OrderKind.CivicFocus, c.Id, target: (int)focus),
            new Order(OrderKind.ImmigrationPolicy, c.Id, target: (int)admission),
            new Order(OrderKind.FissionPolicy, c.Id, target: (int)fission)
        };
        var prepared = ElderDecision.Prepare(w, new Dictionary<int,List<Order>> { [0] = policies },
            new Dictionary<int,ElderPlan[]> { [0] = new[] { new ElderPlan { Camp = c.Id, Intent = intent } } });
        foreach (var p in policies)
            if (!prepared.Orders.Any(o => o.Kind == p.Kind && o.Target == p.Target))
                throw new InvalidOperationException("Policy missing from prepared orders");
        var record = new TurnResolver().Resolve(w, prepared);
        var accepted = ElderDecision.Receipt(prepared,record,0).Single().Accepted;
        if (accepted.Assignments.Sum(a => a.Population) != n ||
            accepted.Assignments.Any(a => labor[a.Role] != a.Population) ||
            accepted.Labor.ExpansionFarmers != build || c.CivicFocus != focus ||
            c.ImmigrationPolicy != admission || c.FissionPolicy != fission ||
            record.Duration != w.Config.TurnDays || w.Camps.Count != 1)
            throw new InvalidOperationException("Changed intervention");
        return new {
            action = new { focus, admission, fission, care, service, build },
            stratification = c.CivicStratification, complexity = c.CivicComplexity,
            coverage = CivicGovernance.CivicCoverage(w,c),
            population = c.Population, food = record.Demographics.Single().FoodReceived,
            intensity = CultivationEconomy.Footprint(w,c).Average(i => w.Tiles[i].Cultivation)
        };
    }

    public static int Emit(int seed, bool cross)
    {
        if (seed != 73 && seed != 79 && seed != 83) return 2;
        if (cross && seed != 83) return 2;
        var json = new JsonSerializerOptions { IncludeFields = true };
        var rng = new Random(seed);
        var policies = new (int focus,int admission,int fission)[] {
            (0,0,0), (1,0,0), (2,0,0), (0,1,0), (0,2,0), (0,0,1), (0,0,2),
            (1,1,2), (2,2,1), (1,2,1), (2,1,2)
        };
        foreach (double lean in seed == 83 ? new[] { -.4, -.05, .05, .4 } : new[] { -.65, -.2, .2, .65 })
        foreach (int land in new[] { 60, 150, 245, 390 })
        foreach (bool established in new[] { false, true })
        {
            var w = FarmHerdCases.Village(seed, .27 + .16 * rng.NextDouble(), land,
                rng.Next(8, 55), rng, out _, out _);
            w.Config.Civic = new CivicGovernanceSettings { Enabled = true,
                StratificationFeedbackStrength = .2, CooperativeInstitutionsEnabled = true };
            w.Config.Validate();
            var c = w.Camps.Single();
            c.StationaryTurns = 5;
            c.StationaryYears = 50;
            c.People.CivicPrecedents.Add(CivicPrecedents.CeremonialIntegration);
            if (established) c.People.CivicPrecedents.Add(CivicPrecedents.CivicOrganization);
            c.CivicComplexity = established ? .65 : .25;
            c.CivicStratification = lean;
            c.CivicCapital = rng.Next(3, 35);
            var snapshot = SaveCodec.Save(w);
            var view = ElderObservation.Build(SaveCodec.Load(snapshot), 0);
            var branches = new List<object>();
            foreach (var p in policies.Take(seed == 83 && !cross ? 11 : 9))
                for (int rule = 0; rule < 3; rule++)
                    branches.Add(Branch(SaveCodec.Load(snapshot), (CivicFocus)p.focus,
                        (ImmigrationPolicy)p.admission, (FissionPolicy)p.fission, rule));
            if (cross)
            {
                var novel = new[] { (1,2,0), (2,1,0), (1,0,2), (2,0,1) };
                foreach (var (focus,admission,fission) in novel)
                    for (int rule = 0; rule < 4; rule++)
                        branches.Add(Branch(SaveCodec.Load(snapshot), (CivicFocus)focus,
                            (ImmigrationPolicy)admission, (FissionPolicy)fission, rule));
            }
            Console.WriteLine(JsonSerializer.Serialize(new { view, branches }, json));
        }
        return 0;
    }
}
