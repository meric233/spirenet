using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Boot;

namespace SpireHost.Driver.Tools;

/// <summary>
/// Read-only teacher-feature probe. Starts one ordinary run and prints available
/// relic queues, stopping at the first policy decision. Never consumes RNG.
/// </summary>
public static class PrivilegeProbe
{
    private sealed class StopPolicy : IPolicy
    {
        public int Decide(Decision decision) => throw new PolicyStopException("privilege probe complete");
    }

    private sealed class Observer : IEpisodeObserver
    {
        public object? Result;

        public void OnEpisodeStart(RunContext ctx)
        {
            try
            {
                Result = new
                {
                    character = ctx.Spec.Character,
                    ascension = ctx.Spec.Ascension,
                    seed = ctx.Seed,
                    bags = new[]
                    {
                        ReadBag("player", ctx.LocalPlayer.RelicGrabBag, ctx),
                        ReadBag("shared", ctx.Run.SharedRelicGrabBag, ctx),
                    },
                };
            }
            catch (Exception e)
            {
                Result = new { error = e.GetBaseException().ToString() };
            }
        }

        public void OnDecision(RunContext ctx, Decision decision, int chosen, bool auto) { }
        public void OnTerminalState(RunContext ctx, EpisodeResult provisional) { }
        public void OnEpisodeEnd(EpisodeResult result) { }
    }

    private static object ReadBag(string scope, RelicGrabBag bag, RunContext ctx)
    {
        Type t = typeof(RelicGrabBag);
        var deques = t.GetField("_deques", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(bag) as IDictionary
            ?? throw new MissingFieldException("RelicGrabBag._deques");
        var rows = new List<object>();
        foreach (RelicRarity rarity in Enum.GetValues<RelicRarity>())
        {
            if (rarity is RelicRarity.None or RelicRarity.Starter) continue;
            var deque = deques[rarity] as List<RelicModel>;
            if (deque == null) continue;
            rows.Add(new
            {
                rarity = rarity.ToString(),
                count = deque.Count,
                front = deque.Take(7).Select(r => r.Id.Entry).ToArray(),
                back = deque.AsEnumerable().Reverse().Take(7).Select(r => r.Id.Entry).ToArray(),
            });
        }
        return new { scope, queues = rows };
    }

    public static int Run(HostSession session, Args a)
    {
        var spec = new EpisodeSpec
        {
            Seed = a.Get("seed", "DRIFT-PROBE1"),
            Characters = new[] { a.Get("character", "IRONCLAD").ToUpperInvariant() },
            Ascension = a.GetInt("ascension", 10),
        };
        var observer = new Observer();
        var driver = new RunDriver(session);
        EpisodeResult result = driver.Run(spec, new StopPolicy(), new EpisodeOptions
        {
            AutoSingle = true, AutoGold = true, ComputeSignatures = false,
            RecordActions = false, MaxPolicyDecisions = 1,
        }, observer);
        object output = observer.Result ?? new
        {
            error = "no state", outcome = result.Outcome.ToString(),
            abort_reason = result.Abort?.Reason.ToString(), abort_detail = result.Abort?.Detail,
        };
        HostIo.Out.WriteLine(JsonSerializer.Serialize(output));
        return observer.Result == null ? 4 : 0;
    }
}
