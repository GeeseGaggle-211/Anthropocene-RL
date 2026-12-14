using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Text.Json;
using Anthropocene.Simulation;

namespace Anthropocene.Model9Bridge
{
    // Round 6 Contract-14 / Schema-33 subprocess bridge speaking JSON-lines and binary-v1 (0x414E5436)
    // aligned 1-to-1 with anthropocene_rl.r6.{r6_bridge, r6_binary_wire, r6_contracts, r6_action_codec}.
    // All stdout writes flow through a single raw Stream so JSON headers and binary slabs never interleave.
    internal static class Program
    {
        private const uint BinarySlabMagic = 0x414E5436u;
        private const string BinaryTransportName = "binary-v1";
        private const string JsonTransportName = "json";

        private static readonly JsonSerializerOptions WireJson = new JsonSerializerOptions
        {
            IncludeFields = true,
            PropertyNamingPolicy = null
        };
        private static readonly JsonSerializerOptions ConfigJson = new JsonSerializerOptions
        {
            IncludeFields = true,
            PropertyNameCaseInsensitive = true
        };

        private static Stream stdout;
        private static ElderModel9Environment environment;
        private static string negotiatedTransport = BinaryTransportName;
        private static bool includePrivileged = true;
        private static string activeOpeningProfile = "AnnualLandFoodOpeningConfig";
        private static SimulationConfig activeProfileConfig;
        private static readonly Dictionary<string, ForkRecord> forks = new Dictionary<string, ForkRecord>(StringComparer.Ordinal);
        private static int nextForkId = 1;
        private static ElderModel9Step lastStep;

        private sealed class ForkRecord
        {
            public ElderModel9Fork Fork;
            public string Digest;
            public int[] ActiveCampIds;
            public int[] DormantCampIds;
        }

        private sealed class SlabBuilder
        {
            private readonly List<object> entries = new List<object>();
            private readonly List<byte[]> chunks = new List<byte[]>();
            private int offset;

            public void AddFloat32(string name, float[] data, int[] shape)
            {
                if (data == null) return;
                byte[] bytes = new byte[data.Length * 4];
                Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
                Append(name, "float32", shape, bytes);
            }

            public void AddUInt8(string name, bool[] data, int[] shape)
            {
                if (data == null) return;
                byte[] bytes = new byte[data.Length];
                for (int i = 0; i < data.Length; i++) bytes[i] = data[i] ? (byte)1 : (byte)0;
                Append(name, "uint8", shape, bytes);
            }

            private void Append(string name, string dtype, int[] shape, byte[] bytes)
            {
                entries.Add(new Dictionary<string, object>
                {
                    ["name"] = name,
                    ["dtype"] = dtype,
                    ["shape"] = shape,
                    ["offset"] = offset,
                    ["nbytes"] = bytes.Length
                });
                chunks.Add(bytes);
                offset += bytes.Length;
            }

            public Dictionary<string, object> Manifest() => new Dictionary<string, object>
            {
                ["transport"] = BinaryTransportName,
                ["magic"] = BinarySlabMagic,
                ["payloadBytes"] = offset,
                ["entries"] = entries
            };

            public byte[] PackSlabBytes()
            {
                byte[] result = new byte[8 + offset];
                Buffer.BlockCopy(BitConverter.GetBytes(BinarySlabMagic), 0, result, 0, 4);
                Buffer.BlockCopy(BitConverter.GetBytes((uint)offset), 0, result, 4, 4);
                int pos = 8;
                foreach (var chunk in chunks)
                {
                    if (chunk.Length > 0) { Buffer.BlockCopy(chunk, 0, result, pos, chunk.Length); pos += chunk.Length; }
                }
                return result;
            }
        }

        private static int Main()
        {
            stdout = Console.OpenStandardOutput();
            using var stdin = new StreamReader(Console.OpenStandardInput(), new UTF8Encoding(false), false, 65536, true);
            activeProfileConfig = TryLoadOpeningConfig(activeOpeningProfile) ?? SimulationConfig.Small(8);
            string line;
            while ((line = stdin.ReadLine()) != null)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                try
                {
                    using var doc = JsonDocument.Parse(line);
                    var root = doc.RootElement;
                    string op = root.TryGetProperty("op", out var opProp) ? opProp.GetString()
                        : root.TryGetProperty("cmd", out var cmdProp) ? cmdProp.GetString() : "";
                    if (op == "quit") break;
                    Handle(op, root);
                }
                catch (Exception ex)
                {
                    WriteFrame(new Dictionary<string, object> { ["error"] = ex.GetType().Name + ": " + ex.Message }, null);
                }
            }
            return 0;
        }

        private static void Handle(string op, JsonElement root)
        {
            switch (op)
            {
                case "schema":
                {
                    if (root.TryGetProperty("transport", out var tp) && tp.ValueKind == JsonValueKind.String)
                        negotiatedTransport = NormalizeTransport(tp.GetString());
                    if (root.TryGetProperty("openingProfile", out var prof) && prof.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(prof.GetString()))
                    {
                        activeOpeningProfile = prof.GetString();
                        activeProfileConfig = TryLoadOpeningConfig(activeOpeningProfile) ?? activeProfileConfig;
                    }
                    WriteFrame(BuildSchemaPayload(negotiatedTransport, activeProfileConfig), null);
                    return;
                }
                case "reset":
                {
                    if (root.TryGetProperty("transport", out var tp) && tp.ValueKind == JsonValueKind.String)
                        negotiatedTransport = NormalizeTransport(tp.GetString());
                    includePrivileged = !root.TryGetProperty("includePrivileged", out var ip) || ip.GetBoolean();
                    string profileName = root.TryGetProperty("openingProfile", out var prof) && prof.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(prof.GetString())
                        ? prof.GetString() : activeOpeningProfile;
                    double horizonYears = root.TryGetProperty("episodeHorizonYears", out var hy) && hy.ValueKind == JsonValueKind.Number
                        ? hy.GetDouble() : 1000.0;
                    bool movementEnabled = !root.TryGetProperty("movement", out var mv) || mv.GetBoolean();
                    int withheld = root.TryGetProperty("withheld", out var wh) && wh.ValueKind == JsonValueKind.Number ? wh.GetInt32() : 0;

                    byte[] snapshot;
                    if (root.TryGetProperty("snapshotB64", out var sb64) && sb64.ValueKind == JsonValueKind.String && !string.IsNullOrEmpty(sb64.GetString()))
                    {
                        snapshot = Convert.FromBase64String(sb64.GetString());
                    }
                    else if (root.TryGetProperty("snapshot", out var snapProp) && snapProp.ValueKind == JsonValueKind.String && !string.IsNullOrEmpty(snapProp.GetString()))
                    {
                        snapshot = Convert.FromBase64String(snapProp.GetString());
                    }
                    else
                    {
                        int seed = root.TryGetProperty("seed", out var sd) ? sd.GetInt32() : 17;
                        RequireUnsealedSeed(seed);
                        int players = root.TryGetProperty("players", out var pl) && pl.ValueKind == JsonValueKind.Number ? pl.GetInt32() : 4;
                        int openingTurns = root.TryGetProperty("openingTurns", out var ot) && ot.ValueKind == JsonValueKind.Number ? ot.GetInt32() : 20;
                        var cfg = LoadOpeningConfigOrThrow(profileName, players);
                        activeOpeningProfile = profileName;
                        activeProfileConfig = cfg;
                        var world = new WorldGenerator().Generate(seed, cfg);
                        world.Config.TrainingWithheldTechnologies = withheld;
                        var resolver = new TurnResolver();
                        for (int t = 0; t < openingTurns && !world.Finished; t++)
                        {
                            var plan = AiPlanning.Decide(world);
                            resolver.Resolve(world, plan.Orders, plan.Traces);
                        }
                        snapshot = SaveCodec.Save(world);
                    }

                    forks.Clear();
                    nextForkId = 1;
                    environment = new ElderModel9Environment
                    {
                        ActorLaborEnabled = true,
                        EmitV14Observation = true,
                        EpisodeHorizonYears = horizonYears,
                        WithheldTechnologies = withheld,
                        TeacherLabels = root.TryGetProperty("teacher", out var tl) && tl.GetBoolean()
                    };
                    var step = environment.Reset(snapshot, movementEnabled);
                    lastStep = step;
                    WriteStepFrame(step, isZeroTimeRetry: false, extraHeader: null);
                    return;
                }
                case "step_labor":
                {
                    RequireEnvironment();
                    JsonElement actElem;
                    if (root.TryGetProperty("directives", out actElem) || root.TryGetProperty("actions", out actElem))
                    {
                        var directives = ParseDirectives(actElem);
                        Dictionary<int, ElderDirective> retry = null;
                        if (root.TryGetProperty("retry", out var retryElem) && retryElem.ValueKind == JsonValueKind.Object)
                            retry = ParseLaborRetries(retryElem);
                        Dictionary<int, string> digests = null;
                        if (root.TryGetProperty("catalogDigests", out var digElem) && digElem.ValueKind == JsonValueKind.Object)
                            digests = ParseDigests(digElem);
                        var step = environment.StepLabor(directives, retry, digests);
                        lastStep = step;
                        WriteStepFrame(step, isZeroTimeRetry: false, extraHeader: null);
                        return;
                    }
                    throw new ArgumentException("step_labor requires 'directives' or 'actions' object");
                }
                case "validate_labor":
                {
                    RequireEnvironment();
                    JsonElement actElem;
                    if (!root.TryGetProperty("directives", out actElem) && !root.TryGetProperty("actions", out actElem))
                        throw new ArgumentException("validate_labor requires 'directives' or 'actions' object");
                    int attemptIndex = root.TryGetProperty("attempt", out var att) && att.ValueKind == JsonValueKind.Number ? att.GetInt32() : 0;
                    Dictionary<int, string> digests = null;
                    if (root.TryGetProperty("catalogDigests", out var digElem) && digElem.ValueKind == JsonValueKind.Object)
                        digests = ParseDigests(digElem);
                    var directives = ParseDirectives(actElem);
                    var attempts = environment.ValidateLabor(directives, attemptIndex, digests);
                    // Build a zero-time retry frame from the current committed decision boundary (zero world mutation).
                    WriteZeroTimeRetryFrame(lastStep, attempts);
                    return;
                }
                case "fork":
                {
                    RequireEnvironment();
                    var fork = environment.Fork(out var forkStep);
                    lastStep = forkStep;
                    string forkId = "fork-" + (nextForkId++).ToString(System.Globalization.CultureInfo.InvariantCulture);
                    var activeIds = forkStep.Villages.Where(v => !v.Terminated && !v.IsDormant).Select(v => v.Camp).OrderBy(x => x).ToArray();
                    var dormantIds = forkStep.Villages.Where(v => !v.Terminated && v.IsDormant).Select(v => v.Camp).OrderBy(x => x).ToArray();
                    forks[forkId] = new ForkRecord { Fork = fork, Digest = forkStep.Fingerprint, ActiveCampIds = activeIds, DormantCampIds = dormantIds };
                    WriteFrame(new Dictionary<string, object>
                    {
                        ["forkId"] = forkId,
                        ["forkDigest"] = forkStep.Fingerprint,
                        ["activeCampIds"] = activeIds,
                        ["dormantCampIds"] = dormantIds
                    }, null);
                    return;
                }
                case "restore":
                {
                    RequireEnvironment();
                    string forkId = root.TryGetProperty("forkId", out var fid) ? fid.GetString()
                        : root.TryGetProperty("fork", out var fOld) ? fOld.GetString() : null;
                    if (string.IsNullOrEmpty(forkId) || !forks.TryGetValue(forkId, out var rec))
                        throw new ArgumentException("unknown forkId: " + forkId);
                    var restoredStep = environment.Restore(rec.Fork);
                    lastStep = restoredStep;
                    var activeIds = restoredStep.Villages.Where(v => !v.Terminated && !v.IsDormant).Select(v => v.Camp).OrderBy(x => x).ToArray();
                    var dormantIds = restoredStep.Villages.Where(v => !v.Terminated && v.IsDormant).Select(v => v.Camp).OrderBy(x => x).ToArray();
                    var extra = new Dictionary<string, object>
                    {
                        ["forkId"] = forkId,
                        ["forkDigest"] = restoredStep.Fingerprint,
                        ["activeCampIds"] = activeIds,
                        ["dormantCampIds"] = dormantIds
                    };
                    WriteStepFrame(restoredStep, isZeroTimeRetry: false, extraHeader: extra);
                    return;
                }
                default:
                    throw new ArgumentException("unsupported op: " + op);
            }
        }

        private static void RequireEnvironment()
        {
            if (environment == null || environment.World == null)
                throw new InvalidOperationException("reset required before " + "operation");
        }

        private static string NormalizeTransport(string value)
        {
            if (string.Equals(value, BinaryTransportName, StringComparison.Ordinal)) return BinaryTransportName;
            if (string.Equals(value, JsonTransportName, StringComparison.Ordinal)) return JsonTransportName;
            throw new ArgumentException("unsupported transport: " + value);
        }

        private static void RequireUnsealedSeed(int seed)
        {
            if (seed >= 3000 && seed <= 3059)
                throw new InvalidOperationException("Confirmation seeds 3000-3059 are sealed.");
        }

        private static string AssemblyMeta(string key)
            => typeof(Program).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>()
                .FirstOrDefault(a => a.Key == key)?.Value ?? "";

        private static SimulationConfig TryLoadOpeningConfig(string profileName)
        {
            try { return LoadOpeningConfigOrThrow(profileName, 8); }
            catch { return null; }
        }

        private static SimulationConfig LoadOpeningConfigOrThrow(string profileName, int players)
        {
            string fileName = profileName.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
                ? profileName : profileName + ".json";
            var searchRoots = new List<string>();
            string envRoot = Environment.GetEnvironmentVariable("ANTHROPOCENE_SIM_ROOT");
            if (!string.IsNullOrWhiteSpace(envRoot)) searchRoots.Add(envRoot);
            string metaRoot = AssemblyMeta("AnthropoceneSimRoot");
            if (!string.IsNullOrWhiteSpace(metaRoot)) searchRoots.Add(metaRoot);
            searchRoots.Add(Directory.GetCurrentDirectory());
            searchRoots.Add(Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "Anthropocene")));
            searchRoots.Add(Path.GetFullPath(Path.Combine(Directory.GetCurrentDirectory(), "..", "Anthropocene")));

            string path = null;
            foreach (var root in searchRoots.Distinct())
            {
                string candidate = Path.Combine(root, "Assets", "_Anthropocene", "Resources", fileName);
                if (File.Exists(candidate)) { path = candidate; break; }
            }
            if (path == null)
                throw new FileNotFoundException("Opening profile JSON not found: " + fileName);
            var cfg = JsonSerializer.Deserialize<SimulationConfig>(File.ReadAllText(path), ConfigJson);
            if (cfg == null) throw new InvalidOperationException("Failed to deserialize opening profile: " + path);
            cfg.Players = players;
            // Ensure active PR #59 features and SmoothCalendar flag alignment if desired by profile; validate cleanly.
            cfg.Validate();
            return cfg;
        }

        private static Dictionary<string, object> BuildSchemaPayload(string transport, SimulationConfig cfg)
        {
            var effectiveCfg = cfg ?? SimulationConfig.Small(8);
            var flags = ElderModel9ContractV14.FeatureFlags(effectiveCfg);
            // Advertise all shipped Contract-14 capabilities supported by this compiled binary.
            string simCommit = AssemblyMeta("AnthropoceneSimulatorCommit");
            if (string.IsNullOrWhiteSpace(simCommit)) simCommit = "local-dev";
            return new Dictionary<string, object>
            {
                ["nativeContract"] = ElderModel9ContractV14.NativeContractVersion,
                ["actionSchema"] = ElderModel9ContractV14.ActionSchemaVersion,
                ["observationSchema"] = ElderModel9ContractV14.ObservationSchemaVersion,
                ["environmentSchema"] = ElderModel9ContractV14.EnvironmentSchemaVersion,
                ["replaySchema"] = ElderModel9ContractV14.ReplaySchemaVersion,
                ["agentObservationSchema"] = ElderModel9ContractV14.AgentObservationSchemaVersion,
                ["privilegedSchema"] = ElderModel9ContractV14.PrivilegedSchemaVersion,
                ["rowSchema"] = ElderModel9ContractV14.RowSchemaVersion,
                ["registryVersion"] = ElderActorLaborContract.RegistryVersion,
                ["reasonRegistryVersion"] = ElderActorLaborContract.ReasonRegistryVersion,
                ["saveCodecMagic"] = SaveCodec.UnifiedMagic,
                ["resumeContinuation"] = ElderModel9ContractV14.ResumeContinuationVersion,
                ["transport"] = transport,
                ["binarySlabMagic"] = BinarySlabMagic,
                ["coreWidth"] = ElderModel9ContractV14.CoreWidth,
                ["coreFeatures"] = ElderModel9ContractV14.CoreFeatureNames,
                ["sets"] = ElderModel9ContractV14.WireSets.Select(s => new Dictionary<string, object>
                {
                    ["name"] = s.Name, ["rows"] = s.Rows, ["width"] = s.Width
                }).ToArray(),
                ["specialtyIds"] = ElderActorLaborContract.SpecialtyIds,
                ["activityIds"] = ElderActorLaborContract.ActivityIds,
                ["resourceIds"] = ElderActorLaborContract.ResourceIds,
                ["craftGoodIds"] = ElderActorLaborContract.CraftGoodIds,
                ["tradeGroupIds"] = ElderActorLaborContract.TradeGroupIds,
                ["livestockSpeciesIds"] = ElderActorLaborContract.LivestockSpeciesIds,
                ["capabilityIds"] = ElderActorLaborContract.CapabilityIds,
                ["reasonIds"] = ElderActorLaborContract.ReasonIds,
                ["registryDigest"] = ElderActorLaborContract.RegistryDigest,
                ["reasonRegistryDigest"] = ElderActorLaborContract.ReasonRegistryDigest,
                ["privilegedLayout"] = ElderModel9Privileged.Layout(),
                ["privilegedLayoutDigest"] = ElderModel9Privileged.LayoutDigest,
                ["elderR6"] = new Dictionary<string, object>
                {
                    ["featureFlags"] = flags,
                    ["stepEnvelopeFields"] = ElderModel9ContractV14.StepEnvelopeFields,
                    ["forkRestoreEnvelopeFields"] = ElderModel9ContractV14.ForkRestoreEnvelopeFields,
                    ["villageEnvelopeFields"] = ElderModel9ContractV14.VillageEnvelopeFields,
                    ["actorGlobalTokenCap"] = ElderModel9ContractV14.ActorGlobalTokenCap,
                    ["criticGlobalTokenCap"] = ElderModel9ContractV14.CriticGlobalTokenCap
                },
                ["buildHash"] = ElderModel9Environment.BuildHash,
                ["simulatorCommit"] = simCommit,
                ["configurationHash"] = SaveCodec.ConfigurationHash(effectiveCfg)
            };
        }

        private static void WriteStepFrame(ElderModel9Step step, bool isZeroTimeRetry, Dictionary<string, object> extraHeader)
        {
            bool useBinary = negotiatedTransport == BinaryTransportName;
            var slab = useBinary ? new SlabBuilder() : null;
            var villages = new List<Dictionary<string, object>>(step.Villages.Count);

            foreach (var v in step.Villages.OrderBy(x => x.Camp))
            {
                bool active = !v.Terminated && !v.IsDormant && v.ObservationV14 != null;
                var row = new Dictionary<string, object>
                {
                    ["campId"] = v.Camp,
                    ["parentCampId"] = v.ParentCampId,
                    ["isDormant"] = v.IsDormant,
                    ["episodeStart"] = !isZeroTimeRetry && v.EpisodeStart,
                    ["terminated"] = v.Terminated,
                    ["founded"] = v.Founded,
                    ["dtPrevYears"] = isZeroTimeRetry ? 0.0 : v.DtPrevYears,
                    ["dtNextYears"] = v.DtNextYears,
                    ["isZeroTimeRetry"] = isZeroTimeRetry,
                    ["executedAction"] = (v.IsDormant || isZeroTimeRetry || v.ExecutedAction == null)
                        ? null : EncodeExecutedAction(v.ExecutedAction),
                    ["reward"] = (v.IsDormant || isZeroTimeRetry) ? 0.0 : v.Welfare,
                    ["population"] = v.Population,
                    ["priorPopulation"] = v.PriorPopulation,
                    ["qol"] = v.QoL,
                    ["nutrition"] = v.Nutrition,
                    ["clothing"] = v.Clothing,
                    ["housing"] = v.Housing,
                    ["catalogDigest"] = v.LaborCatalog?.Digest
                };

                if (active)
                {
                    if (useBinary)
                    {
                        row["observation"] = null;
                        PackActorObservationToSlab(slab, v.Camp, v.ObservationV14);
                        if (includePrivileged && v.PrivilegedView != null)
                        {
                            row["privileged"] = null;
                            PackPrivilegedToSlab(slab, v.Camp, v.PrivilegedView);
                        }
                    }
                    else
                    {
                        row["observation"] = EncodeActorObservationJson(v.ObservationV14);
                        if (includePrivileged && v.PrivilegedView != null)
                            row["privileged"] = EncodePrivilegedJson(v.PrivilegedView);
                    }
                }
                else
                {
                    row["observation"] = null;
                }
                villages.Add(row);
            }

            var header = new Dictionary<string, object>
            {
                ["turn"] = step.Turn,
                ["worldDays"] = step.WorldDays,
                ["nextIntervalYears"] = step.NextIntervalYears,
                ["season"] = step.Season,
                ["seasonPhase"] = step.SeasonPhase,
                ["smoothCalendarActive"] = step.SmoothCalendarActive,
                ["cumulativeEpisodeYears"] = step.CumulativeEpisodeYears,
                ["horizonTruncated"] = step.HorizonTruncated,
                ["fingerprint"] = step.Fingerprint,
                ["villages"] = villages
            };
            if (extraHeader != null)
                foreach (var pair in extraHeader) header[pair.Key] = pair.Value;
            WriteFrame(header, slab);
        }

        private static void WriteZeroTimeRetryFrame(ElderModel9Step basis, Dictionary<int, ElderActorLaborAttempt> attempts)
        {
            // Clone village observations and inject Attempt-0 retry columns on specialties[26..35] & activities[72..83].
            var retryStep = new ElderModel9Step
            {
                Turn = basis.Turn,
                WorldDays = basis.WorldDays,
                NextIntervalYears = basis.NextIntervalYears,
                Season = basis.Season,
                SeasonPhase = basis.SeasonPhase,
                SmoothCalendarActive = basis.SmoothCalendarActive,
                CumulativeEpisodeYears = basis.CumulativeEpisodeYears,
                HorizonTruncated = basis.HorizonTruncated,
                Fingerprint = basis.Fingerprint
            };
            foreach (var v in basis.Villages)
            {
                var copy = new ElderModel9Village
                {
                    Camp = v.Camp, ParentCampId = v.ParentCampId, IsDormant = v.IsDormant,
                    EpisodeStart = false, Terminated = v.Terminated, Founded = v.Founded,
                    DtPrevYears = 0.0, DtNextYears = v.DtNextYears, IsZeroTimeRetry = true,
                    Population = v.Population, PriorPopulation = v.PriorPopulation,
                    QoL = v.QoL, Nutrition = v.Nutrition, Clothing = v.Clothing, Housing = v.Housing,
                    LaborCatalog = v.LaborCatalog?.Copy(),
                    PrivilegedView = v.PrivilegedView?.Copy(),
                    ObservationV14 = v.ObservationV14?.Copy()
                };
                if (copy.ObservationV14 != null && attempts.TryGetValue(v.Camp, out var att))
                    ApplyRetryColumns(copy.ObservationV14, att);
                retryStep.Villages.Add(copy);
            }
            var extra = new Dictionary<string, object>
            {
                ["attempts"] = attempts.OrderBy(p => p.Key).ToDictionary(
                    p => p.Key.ToString(System.Globalization.CultureInfo.InvariantCulture),
                    p => (object)new Dictionary<string, object>
                    {
                        ["valid"] = p.Value.Valid,
                        ["attempt"] = p.Value.Attempt,
                        ["remainingProposals"] = p.Value.RemainingProposals,
                        ["feasibilityCost"] = p.Value.FeasibilityCost,
                        ["violationCount"] = p.Value.Violations?.Length ?? 0
                    })
            };
            WriteStepFrame(retryStep, isZeroTimeRetry: true, extraHeader: extra);
        }

        private static void ApplyRetryColumns(ElderModel9TensorV14 t, ElderActorLaborAttempt att)
        {
            if (att == null) return;
            var spec = t.Sets["specialties"];
            int sw = ElderActorLaborContract.SpecialtyFeatureWidth;
            for (int r = 0; r < ElderActorLaborContract.SpecialtyRows; r++)
            {
                int off = r * sw;
                spec[off + 26] = 1f;
                spec[off + 27] = (float)att.RequestedSpecialtyAllocation[r];
                spec[off + 28] = att.AcceptedSpecialtyResidents[r];
                var rViols = (att.Violations ?? Array.Empty<ElderActorLaborViolation>())
                    .Where(v => v.SpecialtyRows != null && v.SpecialtyRows.Contains(r)).ToArray();
                spec[off + 29] = rViols.Length > 0 ? 1f : 0f;
                spec[off + 30] = rViols.Length;
                spec[off + 31] = rViols.Length > 0 ? (float)rViols.Max(v => v.Severity) : 0f;
                spec[off + 32] = rViols.Any(v => v.Reason == "specialty-sum") ? 1f : 0f;
                spec[off + 33] = rViols.Any(v => v.Reason == "specialty-negative") ? 1f : 0f;
                spec[off + 34] = rViols.Any(v => v.Reason == "specialty-masked-nonzero") ? 1f : 0f;
                spec[off + 35] = rViols.Any(v => v.Reason == "specialty-nonfinite") ? 1f : 0f;
            }
            var act = t.Sets["activities"];
            int aw = ElderActorLaborContract.ActivityFeatureWidth;
            for (int role = 0; role < ElderActorLaborContract.RoleRows; role++)
                for (int a = 0; a < ElderActorLaborContract.ActivityRows; a++)
                {
                    int flat = ElderActorLaborContract.FlatActivity(role, a);
                    int off = flat * aw;
                    act[off + 72] = 1f;
                    act[off + 73] = (float)att.RequestedActivityAllocation[role][a];
                    act[off + 74] = (float)att.RequestedActivityWorkerYears[role][a];
                    act[off + 75] = (float)att.PlannedActivityWorkerYears[role][a];
                    var rViols = (att.Violations ?? Array.Empty<ElderActorLaborViolation>())
                        .Where(v => v.ActivityRows != null && v.ActivityRows.Contains(flat)).ToArray();
                    act[off + 76] = rViols.Length > 0 ? 1f : 0f;
                    act[off + 77] = rViols.Length;
                    act[off + 78] = rViols.Length > 0 ? (float)rViols.Max(v => v.Severity) : 0f;
                    act[off + 79] = rViols.Any(v => v.Reason == "activity-sum") ? 1f : 0f;
                    act[off + 80] = rViols.Any(v => v.Reason == "activity-negative") ? 1f : 0f;
                    act[off + 81] = rViols.Any(v => v.Reason == "activity-masked-nonzero") ? 1f : 0f;
                    act[off + 82] = rViols.Any(v => v.Reason == "activity-nonfinite") ? 1f : 0f;
                    act[off + 83] = (float)att.FeasibilityCost;
                }
        }

        private static void PackActorObservationToSlab(SlabBuilder slab, int campId, ElderModel9TensorV14 t)
        {
            string p = "camp_" + campId.ToString(System.Globalization.CultureInfo.InvariantCulture) + "/obs/";
            slab.AddFloat32(p + "village_core", t.Core, new[] { t.Core.Length });
            slab.AddUInt8(p + "village_core_present", t.CorePresent, new[] { t.CorePresent.Length });
            foreach (var spec in ElderModel9ContractV14.WireSets)
            {
                slab.AddFloat32(p + spec.Name, t.Sets[spec.Name], new[] { spec.Rows, spec.Width });
                slab.AddUInt8(p + spec.Name + "_present", t.RowPresent[spec.Name], new[] { spec.Rows });
            }
            slab.AddFloat32(p + "resources_history", t.ResourcesHistory,
                new[] { ElderActorLaborContract.ResourceRows, ElderActorLaborContract.ResourceHistoryWidth });
            slab.AddUInt8(p + "movement_mask", t.MovementMask, new[] { t.MovementMask.Length });
            slab.AddUInt8(p + "region_movement_mask", t.RegionMovementMask, new[] { t.RegionMovementMask.Length });
        }

        private static void PackPrivilegedToSlab(SlabBuilder slab, int campId, ElderModel9PrivilegedView pv)
        {
            string p = "camp_" + campId.ToString(System.Globalization.CultureInfo.InvariantCulture) + "/priv/";
            for (int f = 0; f < ElderModel9Privileged.Families.Length; f++)
            {
                var fam = ElderModel9Privileged.Families[f];
                slab.AddFloat32(p + "privileged__" + fam.Name, pv.Rows[f], new[] { fam.Rows, fam.Width });
                slab.AddUInt8(p + "privileged__" + fam.Name + "_present", pv.Present[f], new[] { fam.Rows });
            }
        }

        private static Dictionary<string, object> EncodeActorObservationJson(ElderModel9TensorV14 t)
        {
            var dict = new Dictionary<string, object>
            {
                ["village_core"] = InlineTensor("float32", new[] { t.Core.Length }, t.Core),
                ["village_core_present"] = InlineBoolTensor(new[] { t.CorePresent.Length }, t.CorePresent),
                ["resources_history"] = InlineTensor("float32",
                    new[] { ElderActorLaborContract.ResourceRows, ElderActorLaborContract.ResourceHistoryWidth }, t.ResourcesHistory),
                ["movement_mask"] = InlineBoolTensor(new[] { t.MovementMask.Length }, t.MovementMask),
                ["region_movement_mask"] = InlineBoolTensor(new[] { t.RegionMovementMask.Length }, t.RegionMovementMask)
            };
            foreach (var spec in ElderModel9ContractV14.WireSets)
            {
                dict[spec.Name] = InlineTensor("float32", new[] { spec.Rows, spec.Width }, t.Sets[spec.Name]);
                dict[spec.Name + "_present"] = InlineBoolTensor(new[] { spec.Rows }, t.RowPresent[spec.Name]);
            }
            return dict;
        }

        private static Dictionary<string, object> EncodePrivilegedJson(ElderModel9PrivilegedView pv)
        {
            var dict = new Dictionary<string, object>();
            for (int f = 0; f < ElderModel9Privileged.Families.Length; f++)
            {
                var fam = ElderModel9Privileged.Families[f];
                dict["privileged__" + fam.Name] = InlineTensor("float32", new[] { fam.Rows, fam.Width }, pv.Rows[f]);
                dict["privileged__" + fam.Name + "_present"] = InlineBoolTensor(new[] { fam.Rows }, pv.Present[f]);
            }
            return dict;
        }

        private static Dictionary<string, object> InlineTensor(string dtype, int[] shape, float[] flat)
            => new Dictionary<string, object> { ["dtype"] = dtype, ["shape"] = shape, ["data"] = flat };

        private static Dictionary<string, object> InlineBoolTensor(int[] shape, bool[] flat)
        {
            var vals = new int[flat.Length];
            for (int i = 0; i < flat.Length; i++) vals[i] = flat[i] ? 1 : 0;
            return new Dictionary<string, object> { ["dtype"] = "uint8", ["shape"] = shape, ["data"] = vals };
        }

        private static Dictionary<string, object> EncodeExecutedAction(ElderDirective d) => new Dictionary<string, object>
        {
            ["schemaVersion"] = d.SchemaVersion,
            ["movement"] = d.MovementCandidate,
            ["fissionPolicy"] = Math.Max(0, d.FissionPolicy),
            ["immigrationPolicy"] = Math.Max(0, d.ImmigrationPolicy),
            ["civicFocus"] = Math.Max(0, d.CivicFocus),
            ["subsistenceAutomatic"] = d.SubsistenceAutomatic,
            ["subsistenceFishHomePercent"] = d.SubsistenceFishHomePercent,
            ["subsistencePastureHomePercent"] = d.SubsistencePastureHomePercent,
            ["subsistenceOveruseFish"] = d.SubsistenceOveruseFish,
            ["subsistenceOverusePasture"] = d.SubsistenceOverusePasture,
            ["pastureMode"] = Math.Max(0, d.PastureMode),
            ["pastureDestinationRow"] = d.PastureDestinationRow,
            ["pastureAwayPercent"] = d.PastureAwayPercent,
            ["pastureAcceptPaid"] = d.PastureAcceptPaid,
            ["pastureMaxPrice"] = d.PastureMaxPrice,
            ["livestockAutomatic"] = d.LivestockAutomatic,
            ["livestockBuy"] = d.LivestockBuy,
            ["livestockSell"] = d.LivestockSell,
            ["livestockUseTraction"] = d.LivestockUseTraction,
            ["livestockSpecies"] = d.LivestockSpecies ?? "cattle",
            ["livestockSpeciesIndex"] = d.LivestockSpeciesIndex,
            ["livestockTargetAnimals"] = d.LivestockTargetAnimals,
            ["livestockMaxSalePercent"] = d.LivestockMaxSalePercent,
            ["livestockMinPrice"] = d.LivestockMinPrice,
            ["livestockMaxPrice"] = d.LivestockMaxPrice,
            ["livestockSavingsFraction"] = d.LivestockSavingsFraction,
            ["expeditionMode"] = Math.Max(0, d.ExpeditionMode),
            ["expeditionSiteRow"] = d.ExpeditionSiteRow,
            ["expeditionMaxCrewPercent"] = d.ExpeditionMaxCrewPercent,
            ["allowScouting"] = d.AllowScouting,
            ["weirTargetRow"] = d.WeirTargetRow,
            ["irrigationTargetRow"] = d.IrrigationTargetRow,
            ["protectedClothingFraction"] = d.ProtectedClothingFraction < 0 ? 0.0 : d.ProtectedClothingFraction,
            ["tradeGate"] = d.TradeGate ?? Enumerable.Repeat(ElderTrade.Make, ElderTrade.Groups.Length).ToArray(),
            ["tradeValue"] = d.TradeValue ?? Enumerable.Repeat(1.0, ElderTrade.Groups.Length).ToArray(),
            ["tradeExportShare"] = d.TradeExportShare < 0 ? 0.0 : d.TradeExportShare,
            ["laborSpecialtyAllocation"] = d.LaborSpecialtyAllocation,
            ["laborActivityAllocation"] = d.LaborActivityAllocation
        };

        private static Dictionary<int, ElderDirective> ParseDirectives(JsonElement obj)
        {
            if (obj.ValueKind != JsonValueKind.Object)
                throw new ArgumentException("directives must be a JSON object");
            var map = new Dictionary<int, ElderDirective>();
            foreach (var item in obj.EnumerateObject())
                map[int.Parse(item.Name)] = ParseDirectiveV13(item.Value);
            return map;
        }

        private static Dictionary<int, ElderDirective> ParseLaborRetries(JsonElement obj)
        {
            var map = new Dictionary<int, ElderDirective>();
            foreach (var item in obj.EnumerateObject())
                map[int.Parse(item.Name)] = new ElderDirective
                {
                    SchemaVersion = ElderActorLaborContract.ActionSchemaVersion,
                    LaborSpecialtyAllocation = item.Value.GetProperty("laborSpecialtyAllocation").Deserialize<double[]>(WireJson),
                    LaborActivityAllocation = item.Value.GetProperty("laborActivityAllocation").Deserialize<double[][]>(WireJson)
                };
            return map;
        }

        private static Dictionary<int, string> ParseDigests(JsonElement obj)
        {
            var map = new Dictionary<int, string>();
            foreach (var item in obj.EnumerateObject()) map[int.Parse(item.Name)] = item.Value.GetString();
            return map;
        }

        private static ElderDirective ParseDirectiveV13(JsonElement e)
        {
            int schema = e.TryGetProperty("schemaVersion", out var sv) ? sv.GetInt32() : ElderActorLaborContract.ActionSchemaVersion;
            var d = new ElderDirective
            {
                SchemaVersion = schema,
                MovementCandidate = e.TryGetProperty("movement", out var mv) ? mv.GetInt32() : -1,
                FissionPolicy = e.TryGetProperty("fissionPolicy", out var fp) ? fp.GetInt32()
                    : e.TryGetProperty("fission", out var fOld) ? fOld.GetInt32() : 0,
                TradeValue = e.TryGetProperty("tradeValue", out var tv) && tv.ValueKind == JsonValueKind.Array
                    ? tv.Deserialize<double[]>(WireJson) : Enumerable.Repeat(1.0, ElderTrade.Groups.Length).ToArray(),
                TradeGate = e.TryGetProperty("tradeGate", out var tg) && tg.ValueKind == JsonValueKind.Array
                    ? tg.Deserialize<int[]>(WireJson) : Enumerable.Repeat(ElderTrade.Make, ElderTrade.Groups.Length).ToArray(),
                TradeExportShare = e.TryGetProperty("tradeExportShare", out var tes) && tes.ValueKind == JsonValueKind.Number ? tes.GetDouble()
                    : e.TryGetProperty("tradeShare", out var tsOld) && tsOld.ValueKind == JsonValueKind.Number ? tsOld.GetDouble() : 0.0,
                LaborSpecialtyAllocation = e.TryGetProperty("laborSpecialtyAllocation", out var lsa) && lsa.ValueKind == JsonValueKind.Array
                    ? lsa.Deserialize<double[]>(WireJson) : null,
                LaborActivityAllocation = e.TryGetProperty("laborActivityAllocation", out var laa) && laa.ValueKind == JsonValueKind.Array
                    ? laa.Deserialize<double[][]>(WireJson) : null
            };
            if (e.TryGetProperty("immigrationPolicy", out var imm) && imm.ValueKind == JsonValueKind.Number) d.ImmigrationPolicy = imm.GetInt32();
            if (e.TryGetProperty("civicFocus", out var cf) && cf.ValueKind == JsonValueKind.Number) d.CivicFocus = cf.GetInt32();
            if (e.TryGetProperty("subsistenceFishHomePercent", out var sfh) && sfh.ValueKind == JsonValueKind.Number)
            {
                d.SubsistencePolicySpecified = true;
                d.SubsistenceAutomatic = e.TryGetProperty("subsistenceAutomatic", out var sa) && sa.GetBoolean();
                d.SubsistenceFishHomePercent = sfh.GetDouble();
                if (e.TryGetProperty("subsistencePastureHomePercent", out var sph) && sph.ValueKind == JsonValueKind.Number) d.SubsistencePastureHomePercent = sph.GetDouble();
                if (e.TryGetProperty("subsistenceOveruseFish", out var sof)) d.SubsistenceOveruseFish = sof.GetBoolean();
                if (e.TryGetProperty("subsistenceOverusePasture", out var sop)) d.SubsistenceOverusePasture = sop.GetBoolean();
            }
            if (e.TryGetProperty("pastureMode", out var pm) && pm.ValueKind == JsonValueKind.Number)
            {
                d.PastureMode = pm.GetInt32();
                if (e.TryGetProperty("pastureDestinationRow", out var pd) && pd.ValueKind == JsonValueKind.Number) d.PastureDestinationRow = pd.GetInt32();
                if (e.TryGetProperty("pastureAwayPercent", out var pa) && pa.ValueKind == JsonValueKind.Number) d.PastureAwayPercent = pa.GetDouble();
                if (e.TryGetProperty("pastureAcceptPaid", out var pp)) d.PastureAcceptPaid = pp.GetBoolean();
                if (e.TryGetProperty("pastureMaxPrice", out var pmp) && pmp.ValueKind == JsonValueKind.Number) d.PastureMaxPrice = pmp.GetDouble();
            }
            if (e.TryGetProperty("livestockBuy", out var lb))
            {
                d.LivestockPolicySpecified = true;
                d.LivestockAutomatic = e.TryGetProperty("livestockAutomatic", out var la) && la.GetBoolean();
                d.LivestockBuy = lb.GetBoolean();
                if (e.TryGetProperty("livestockSell", out var ls)) d.LivestockSell = ls.GetBoolean();
                if (e.TryGetProperty("livestockUseTraction", out var lt)) d.LivestockUseTraction = lt.GetBoolean();
                if (e.TryGetProperty("livestockSpecies", out var lsp) && lsp.ValueKind == JsonValueKind.String) d.LivestockSpecies = lsp.GetString();
                if (e.TryGetProperty("livestockSpeciesIndex", out var lsi) && lsi.ValueKind == JsonValueKind.Number) d.LivestockSpeciesIndex = lsi.GetInt32();
                if (e.TryGetProperty("livestockTargetAnimals", out var lta) && lta.ValueKind == JsonValueKind.Number) d.LivestockTargetAnimals = lta.GetInt32();
                if (e.TryGetProperty("livestockMaxSalePercent", out var lms) && lms.ValueKind == JsonValueKind.Number) d.LivestockMaxSalePercent = lms.GetDouble();
                if (e.TryGetProperty("livestockMinPrice", out var lmin) && lmin.ValueKind == JsonValueKind.Number) d.LivestockMinPrice = lmin.GetDouble();
                if (e.TryGetProperty("livestockMaxPrice", out var lmax) && lmax.ValueKind == JsonValueKind.Number) d.LivestockMaxPrice = lmax.GetDouble();
                if (e.TryGetProperty("livestockSavingsFraction", out var lsf) && lsf.ValueKind == JsonValueKind.Number) d.LivestockSavingsFraction = lsf.GetDouble();
            }
            if (e.TryGetProperty("expeditionMode", out var em) && em.ValueKind == JsonValueKind.Number)
            {
                d.ExpeditionMode = em.GetInt32();
                if (e.TryGetProperty("expeditionSiteRow", out var es) && es.ValueKind == JsonValueKind.Number) d.ExpeditionSiteRow = es.GetInt32();
                if (e.TryGetProperty("expeditionMaxCrewPercent", out var ec) && ec.ValueKind == JsonValueKind.Number) d.ExpeditionMaxCrewPercent = ec.GetDouble();
                if (e.TryGetProperty("allowScouting", out var asc)) d.AllowScouting = asc.GetBoolean();
            }
            if (e.TryGetProperty("weirTargetRow", out var wt) && wt.ValueKind == JsonValueKind.Number) d.WeirTargetRow = wt.GetInt32();
            if (e.TryGetProperty("irrigationTargetRow", out var it) && it.ValueKind == JsonValueKind.Number) d.IrrigationTargetRow = it.GetInt32();
            if (e.TryGetProperty("protectedClothingFraction", out var pcf) && pcf.ValueKind == JsonValueKind.Number) d.ProtectedClothingFraction = pcf.GetDouble();
            return d;
        }

        private static void WriteFrame(Dictionary<string, object> header, SlabBuilder slab)
        {
            byte[] slabBytes = null;
            if (slab != null)
            {
                header["binarySlab"] = slab.Manifest();
                slabBytes = slab.PackSlabBytes();
            }
            byte[] jsonBytes = JsonSerializer.SerializeToUtf8Bytes(header, WireJson);
            stdout.Write(jsonBytes, 0, jsonBytes.Length);
            stdout.WriteByte((byte)'\n');
            if (slabBytes != null)
                stdout.Write(slabBytes, 0, slabBytes.Length);
            stdout.Flush();
        }
    }
}
