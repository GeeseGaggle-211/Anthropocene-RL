using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Anthropocene.Simulation;

// Offline expert data and closed-loop evaluation. Nothing here is linked
// into the production simulator. Each fixture contains one owned village.
internal sealed class WorkforceCases
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private readonly bool rollout;
    private readonly List<WorldState> worlds = new();
    public WorkforceCases(bool rollout) => this.rollout = rollout;

    public sealed class Request
    {
        public Dictionary<string, int> workers { get; set; }
        public double expansion { get; set; }
        public int? target { get; set; }
        public double breeding { get; set; }
    }

    private static Request Project(EconomicIntent intent, int n)
    {
        var workers = intent.Assignments.ToDictionary(a => a.Role, a => a.Population);
        // The simulator gives unassigned residents the gatherer role.
        int free = n - workers.Values.Sum();
        if (free < 0) throw new InvalidOperationException("Over-assigned expert");
        if (free > 0) workers[WorkforceRoles.Gatherer] = workers.GetValueOrDefault(WorkforceRoles.Gatherer) + free;
        return new Request { workers = workers, expansion = intent.Labor?.ExpansionFarmers ?? 0,
            target = intent.HerdTargetSet ? intent.HerdTarget : null, breeding = intent.ManagedBreedingIntensity };
    }

    private static Request Expert(WorldState w, out PreparedTurn plan)
    {
        var c = w.Camps.Single();
        c.EconomyAutomationTurns = -1;
        plan = TurnPlanner.Prepare(w, new Dictionary<int, List<Order>>());
        if (!plan.AutomatedCamps.Contains(c.Id)) throw new InvalidOperationException("Missing teacher");
        return Project(plan.Orders.Single(o => o.Kind == OrderKind.Economy && o.Entity == c.Id).Economy, c.Population);
    }

    private static object Outcome(WorldState w, TurnRecord record, Request action)
    {
        if (record.Duration != w.Config.DaysPerYear * 10) throw new InvalidOperationException("Wrong duration");
        var d = record.Demographics.Single();
        var c = w.Camps.Single();
        return new { action, food = d.FoodReceived, crop = d.TerrestrialFood, product = d.AnimalFood,
            slaughter = d.SlaughterFood, population = c.Population,
            herd = w.Herds.Where(h => h.DomesticCamp == c.Id).Sum(h => h.Animals),
            q = CultivationEconomy.Footprint(w, c).Average(i => w.Tiles[i].Cultivation) };
    }

    private static object Step(WorldState w, Request a)
    {
        var c = w.Camps.Single();
        if (a.workers.Values.Any(x => x <= 0) || a.workers.Values.Sum() != c.Population)
            throw new ArgumentException("Need exactly one job per resident");
        var intent = EconomicIntent.From(c);
        intent.AutomationTurns = 0;
        intent.Labor = new EconomicLaborPlan { ExpansionFarmers = a.expansion };
        intent.Assignments = a.workers.Select(kv => new PopulationAssignment {
            Role = kv.Key, Population = kv.Value }).ToList();
        intent.ManagedBreedingIntensity = a.breeding;
        intent.HerdTargetSet = a.target.HasValue;
        intent.HerdTarget = a.target ?? 0;
        var order = new ElderPlan { Camp = c.Id, Intent = intent, Idle = 0 };
        var prepared = ElderDecision.Prepare(w, new Dictionary<int, List<Order>>(),
            new Dictionary<int, ElderPlan[]> { [c.Player] = new[] { order } });
        if (prepared.AutomatedCamps.Contains(c.Id)) throw new InvalidOperationException("Manual plan overridden");
        var record = new TurnResolver().Resolve(w, prepared);
        var receipt = ElderDecision.Receipt(prepared, record, c.Player).Single();
        var accepted = Project(receipt.Accepted, a.workers.Values.Sum());
        if (receipt.Idle != 0 || accepted.expansion != a.expansion || accepted.target != a.target ||
            accepted.breeding != a.breeding || !a.workers.OrderBy(p => p.Key).SequenceEqual(accepted.workers.OrderBy(p => p.Key)))
            throw new InvalidOperationException("Unexpected labor or herd change");
        return Outcome(w, record, a);
    }

    private static void Emit(object x) => Console.WriteLine(JsonSerializer.Serialize(x, Json));

    public void Add(WorldState w, int seed)
    {
        if (rollout)
        {
            if (seed != 83) throw new ArgumentException("Evaluation seed required");
            worlds.Add(w);
            return;
        }
        var projected = seed == 83 ? SaveCodec.Load(SaveCodec.Save(w)) : null;
        for (int step = 0; step < 3; step++)
        {
            var view = ElderObservation.Build(w, 0);
            int n = w.Camps.Single().Population;
            var snapshot = SaveCodec.Save(w);
            var teacher = Expert(w, out var plan);
            var native = Outcome(w, new TurnResolver().Resolve(w, plan), teacher);
            // Paired labels share one pre-decision state. No branch features
            // enter the policy. The forecast decoder sees the action as well.
            object Fork(int herders, int expansion)
            {
                var jobs = new Dictionary<string,int> { [WorkforceRoles.Farmer] = n - herders };
                if (herders > 0) jobs.Add(WorkforceRoles.Herder, herders);
                return Step(SaveCodec.Load(snapshot), new Request { workers = jobs, expansion = expansion });
            }
            var paired = new[] { Step(SaveCodec.Load(snapshot), teacher),
                Fork(0, 0), Fork(n / 10, 0), Fork(n / 10, n / 2) };
            object replay = null;
            if (projected != null)
            {
                var copy = SaveCodec.Load(SaveCodec.Save(projected));
                replay = Step(projected, Expert(copy, out _));
            }
            Emit(new { step, view, native, paired, replay });
        }
    }

    public void Finish()
    {
        if (!rollout) return;
        for (int step = 0; step < 3; step++)
        {
            foreach (var w in worlds) Emit(ElderObservation.Build(w, 0));
            Console.Out.Flush();
            var responses = new List<object>();
            foreach (var w in worlds)
                responses.Add(Step(w, JsonSerializer.Deserialize<Request>(Console.ReadLine(), Json)));
            Emit(responses);
            Console.Out.Flush();
        }
    }
}
