// Replay-only observer of the simulator's existing fission diagnostics. Never an actor process.
// All public commands and replies are unmodified. Private observations go to a separate file.
using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using Anthropocene.Simulation;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length != 1 || args[0] != "--privileged") return 2;

var host = typeof(WorldState).Assembly.GetType("DecisionSession", throwOnError: true);
var session = Activator.CreateInstance(host, new object[] { true });
var execute = host.GetMethod("Execute");
var current = host.GetField("current", BindingFlags.NonPublic | BindingFlags.Instance);
var trace = typeof(Fission).GetField("Diagnostic", BindingFlags.NonPublic | BindingFlags.Static);
if (execute == null || current == null || trace == null || trace.GetValue(null) != null)
    throw new InvalidOperationException("Unsupported diagnostic host");
var options = new JsonSerializerOptions { IncludeFields = true };

while (Console.ReadLine() is string line)
{
    using var request = JsonDocument.Parse(line);
    var cmd = request.RootElement;
    bool step = cmd.GetProperty("op").GetString() == "step";
    if (step) trace.SetValue(null, Activator.CreateInstance(trace.FieldType));
    var reply = execute.Invoke(session, new object[] { line });
    if (step)
    {
        var rows = (IDictionary)trace.GetValue(null);
        trace.SetValue(null, null);
        var camps = new SortedDictionary<int, object>();
        foreach (DictionaryEntry item in rows) camps.Add((int)item.Key, item.Value);
        // A copy of settled state, never put back into the session.
        var w = SaveCodec.Load((byte[])current.GetValue(session));
        var cfg = w.Config;
        var last = w.History.Last();
        Console.Error.WriteLine(JsonSerializer.Serialize(new {
            Nonce = cmd.GetProperty("nonce").GetString(), last.Turn,
            Rules = new {
                Physical = PhysicalDemography.Enabled(cfg), cfg.FissionMinimumDaughter,
                cfg.FissionDaughterCooldownTurns, Sites = cfg.FissionSiteSelection.ToString(),
                Policies = Enum.GetValues<FissionPolicy>().Select(p => new {
                    Code = (int)p, Name = p.ToString(), Share = Kinship.DaughterPercent(p),
                    Gain = Kinship.GainThreshold(cfg, p), Affinity = Kinship.PolicyAffinity(p)
                })
            },
            Reports = last.Fissions.Select(x => new {
                x.ParentCamp, x.DaughterCamp, x.ParentBefore, x.Daughter, Policy = (int)x.Policy,
                Trigger = x.Trigger.ToString()
            }),
            Camps = camps
        }, options));
    }
    Console.WriteLine(reply);
}
return 0;
