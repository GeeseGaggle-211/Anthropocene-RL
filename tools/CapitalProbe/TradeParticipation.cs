using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using Anthropocene.Simulation;

// Human slot 0 does not trade under native automation. A direct publication
// can settle only if its owner is eligible on the *next* decision. Assign an
// ordinary free slot at fixture construction, without changing Trade.Eligible.
internal static class TradeParticipation
{
    private static readonly JsonSerializerOptions Json = new() { IncludeFields = true };
    private static readonly JsonSerializerOptions Inputs = new()
    {
        IncludeFields = true, Converters = { new JsonStringEnumConverter() },
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow
    };

    internal static int Emit(string[] args)
    {
        if (args.Length < 3) return 2;
        int number = int.Parse(args[2], CultureInfo.InvariantCulture);
        if (args.Length == 3 && args[1] == "rolling") return RollingMarket.Participation(number);
        if (args.Length == 4 && args[1] == "market") return Market(args[3], number);
        if (args.Length == 5 && args[1] == "map")
            return Map(number, Enum.Parse<WorldShape>(args[3]), args[4].Split(',').Select(int.Parse).ToArray());
        return 2;
    }

    private static int Market(string panel, int count)
    {
        if (count < 1 || count > 224 || panel is not ("mix" or "fusion" or "frontier")) return 2;
        var random = OpportunityCases.Stream(83, panel);
        for (int i = 0; i < count; i++)
        {
            var scene = OpportunityCases.Draw(83, i, panel, random);
            int owner = OrdinarySlot(scene.world);
            byte[] bytes = SaveCodec.Save(scene.world);
            var view = ElderObservation.Build(SaveCodec.Load(bytes), owner);
            bool same = JsonSerializer.Serialize(view, Json) == JsonSerializer.Serialize(scene.view, Json);
            var automatic = OpportunityCases.Period(SaveCodec.Load(bytes), scene.good, scene.ask,
                native: true, owner: owner);
            var direct = scene.actions.Select(a => OpportunityCases.Period(SaveCodec.Load(bytes), scene.good,
                scene.ask, a, owner: owner)).ToArray();
            Console.WriteLine(JsonSerializer.Serialize(new { i, scene.good, same, automatic, direct }, Json));
        }
        return 0;
    }

    private static int Map(int seed, WorldShape shape, int[] ages)
    {
        var world = LandscapeCases.World(seed, shape);
        for (int t = 0; t <= ages.Max(); t++)
        {
            if (ages.Contains(t))
            {
                var temp = SaveCodec.Load(SaveCodec.Save(world));
                int id = MovePlayer(temp);
                if (id < 0) throw new InvalidOperationException("Lost focal owner");
                var bytes = SaveCodec.Save(temp);
                var view = ElderObservation.Build(SaveCodec.Load(bytes), id);
                var ai = AiPlanning.Decide(SaveCodec.Load(bytes));
                Console.WriteLine(JsonSerializer.Serialize(new { t, id, view }, Json));
                var actions = JsonSerializer.Deserialize<LandscapeCases.Proposal[]>(Console.ReadLine(), Inputs);
                var native = LandscapeCases.Run(bytes, id, ai, null);
                var direct = actions.Select(a => LandscapeCases.Run(bytes, id, ai, a)).ToArray();
                Console.WriteLine(JsonSerializer.Serialize(new { t, native, direct }, Json));
            }
            if (t < ages.Max()) LandscapeCases.Native(world);
        }
        return 0;
    }

    internal static int MovePlayer(WorldState w)
    {
        if (!w.Camps.Any(c => c.Player == 0)) return -1;
        int next = w.AllocatePlayer();
        foreach (var group in w.Societies.Where(s => s.Player == 0)) group.Player = next;
        foreach (var party in w.Hunters.Where(h => h.Player == 0)) party.Player = next;
        Ownership.Bind(w);
        foreach (var s in w.Societies.Where(s => s.Memory != null))
            foreach (var c in s.Memory.Contacts.Where(c => c.Owner == 0)) c.Owner = next;
        if (w.Camps.Any(c => c.Player == 0) || w.Hunters.Any(h => h.Player == 0))
            throw new InvalidOperationException("Incomplete player assignment");
        return next;
    }

    internal static int OrdinarySlot(WorldState w)
    {
        if (w.Camps.Count != 2 || w.PlayerCount != 2)
            throw new InvalidOperationException("Expected a pair of villages");
        var home = OpportunityWorld.Home(w);
        var market = OpportunityWorld.Peer(w);
        int next = MovePlayer(w);
        if (home.Player != next || !Trade.Eligible(w, home) || !Trade.Eligible(w, market))
            throw new InvalidOperationException("Both towns must be eligible for ordinary exchange");
        return next;
    }
}
