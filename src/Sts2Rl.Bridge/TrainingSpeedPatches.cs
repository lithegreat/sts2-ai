using System;
using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Nodes.Vfx.Utilities;

namespace Sts2Rl.Bridge;

/// <summary>
/// Headless RL training-only Harmony patches that eliminate wall-clock visual delays
/// (hitstop TimeScale resets and anti-misclick tick cooldowns). Never loaded in Sts2AiAutoPlay.
/// </summary>
internal static class TrainingSpeedPatches
{
    private const BindingFlags NonPublicInstance = BindingFlags.Instance | BindingFlags.NonPublic;
    private static readonly FieldInfo? ChooseCardOpenedTicksField =
        typeof(NChooseACardSelectionScreen).GetField("_openedTicks", NonPublicInstance);
    private static readonly FieldInfo? TreasureOpenedTicksField =
        typeof(NTreasureRoomRelicCollection).GetField("_openedTicks", NonPublicInstance);

    private static Harmony? _harmony;
    private static volatile bool _enabled;

    public static void SetEnabled(bool enabled)
    {
        _enabled = enabled;
        if (!enabled || _harmony != null)
        {
            return;
        }

        try
        {
            var harmony = new Harmony("sts2rl.bridge.training_speed");

            MethodInfo? doHitStop = typeof(NHitStop).GetMethod(
                nameof(NHitStop.DoHitStop),
                BindingFlags.Instance | BindingFlags.Public);
            if (doHitStop != null)
            {
                harmony.Patch(
                    doHitStop,
                    prefix: new HarmonyMethod(typeof(TrainingSpeedPatches), nameof(SkipHitStopPrefix)));
            }

            MethodInfo? chooseCardOpened = typeof(NChooseACardSelectionScreen).GetMethod(
                nameof(NChooseACardSelectionScreen.AfterOverlayOpened),
                BindingFlags.Instance | BindingFlags.Public);
            if (chooseCardOpened != null)
            {
                harmony.Patch(
                    chooseCardOpened,
                    postfix: new HarmonyMethod(typeof(TrainingSpeedPatches), nameof(ClearChooseCardCooldownPostfix)));
            }

            MethodInfo? treasurePick = typeof(NTreasureRoomRelicCollection).GetMethod(
                "PickRelic",
                NonPublicInstance);
            if (treasurePick != null)
            {
                harmony.Patch(
                    treasurePick,
                    prefix: new HarmonyMethod(typeof(TrainingSpeedPatches), nameof(ClearTreasureCooldownPrefix)));
            }

            _harmony = harmony;
        }
        catch
        {
            // Never break worker startup if a future game update renames an internal visual hook.
        }
    }

    private static bool SkipHitStopPrefix()
    {
        // Returning false skips the 0.15-0.6s wall-clock freeze AND prevents NHitStop from resetting Engine.TimeScale=1.0.
        return !_enabled;
    }

    private static void ClearChooseCardCooldownPostfix(NChooseACardSelectionScreen __instance)
    {
        if (_enabled && ChooseCardOpenedTicksField != null)
        {
            ChooseCardOpenedTicksField.SetValue(__instance, 0UL);
        }
    }

    private static void ClearTreasureCooldownPrefix(NTreasureRoomRelicCollection __instance)
    {
        if (_enabled && TreasureOpenedTicksField != null)
        {
            TreasureOpenedTicksField.SetValue(__instance, 0UL);
        }
    }
}
