// Offline diagnosis of a rejected fully native decision after a frozen opening.
// The private diagnostic log goes only to stderr. Never run this in an actor process.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using Anthropocene.Simulation;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length != 1 || args[0] != "--privileged") return 2;

// Use the same internal test hooks as the simulator's self tests. Keep the standard
// coordinator protocol, including the generic rejection returned to the caller.
var host = typeof(WorldState).Assembly.GetType("DecisionSession", throwOnError: true);
var session = Activator.CreateInstance(host, new object[] { true });
var execute = host.GetMethod("Execute");
const BindingFlags instance = BindingFlags.NonPublic | BindingFlags.Instance;
var failure = host.GetProperty("Failure", instance);
var current = host.GetField("current", instance);
var reachable = typeof(PastureEconomy).GetMethod("Reachable", BindingFlags.NonPublic | BindingFlags.Static);
if (execute == null || failure == null || current == null || reachable == null)
    throw new InvalidOperationException("Unsupported diagnostic host");

while (Console.ReadLine() is string line)
{
    using var request = JsonDocument.Parse(line);
    var cmd = request.RootElement;
    byte[] before = cmd.GetProperty("op").GetString() == "step" ? (byte[])current.GetValue(session) : null;
    var reply = execute.Invoke(session, new object[] { line });
    if (before != null)
    {
        // Decode a private copy only after the step. No queries or edits to the live world.
        var w = SaveCodec.Load(before);
        var index = new PlanningIndex(w);
        var destinations = new List<object>();
        foreach (var c in w.Camps.Where(c => PastureEconomy.Policy(c).Mode == PastureMode.Destination).OrderBy(c => c.Id))
        {
            int tile = PastureEconomy.Policy(c).Destination;
            var seen = index.Visible(c.Player);
            var allowed = (Dictionary<int, int>)reachable.Invoke(null, new object[] { w, c, seen });
            destinations.Add(new {
                c.Player, Camp = c.Id, Home = c.Tile, c.Population, Destination = tile, Seen = seen.Contains(tile),
                Husbandry = CultivationEconomy.HusbandryEnabled(c), Range = w.Config.Pastures.MaximumDistance,
                Steps = allowed.GetValueOrDefault(tile, -1)
            });
        }
        var error = failure.GetValue(session) as Exception;
        Console.Error.WriteLine(JsonSerializer.Serialize(new {
            Nonce = cmd.GetProperty("nonce").GetString(), w.Turn, Destinations = destinations,
            Error = error?.GetType().FullName, Message = error?.Message
        }));
    }
    Console.WriteLine(reply);
}
return 0;
