using System;
using System.Reflection;
using System.Threading.Tasks;
using HarmonyLib;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Multiplayer.Replay;
using MegaCrit.Sts2.Core.Nodes.Audio;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Nodes.Vfx;
using MegaCrit.Sts2.Core.Nodes.Vfx.Utilities;
using MegaCrit.Sts2.Core.Saves;

namespace Sts2Rl.Bridge;

/// <summary>
/// Headless RL training-only Harmony patches that eliminate wall-clock visual delays,
/// hitstop TimeScale resets, cosmetic VFX/particles, card-fly loops, screen shake,
/// audio updates, replay recording, and disk save I/O. Never loaded in Sts2AiAutoPlay.
/// </summary>
internal static class TrainingSpeedPatches
{
    private const BindingFlags NonPublicInstance = BindingFlags.Instance | BindingFlags.NonPublic;
    private const BindingFlags PublicStatic = BindingFlags.Static | BindingFlags.Public;
    private const BindingFlags PublicInstance = BindingFlags.Instance | BindingFlags.Public;

    private static readonly FieldInfo? ChooseCardOpenedTicksField =
        typeof(NChooseACardSelectionScreen).GetField("_openedTicks", NonPublicInstance);
    private static readonly FieldInfo? TreasureOpenedTicksField =
        typeof(NTreasureRoomRelicCollection).GetField("_openedTicks", NonPublicInstance);
    private static readonly FieldInfo? CardFlyCardField =
        typeof(NCardFlyVfx).GetField("_card", NonPublicInstance);
    private static readonly FieldInfo? CardFlyIsAddingField =
        typeof(NCardFlyVfx).GetField("_isAddingToPile", NonPublicInstance);
    private static readonly PropertyInfo? CardFlySwooshProp =
        typeof(NCardFlyVfx).GetProperty(nameof(NCardFlyVfx.SwooshAwayCompletion), PublicInstance);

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
            var skipVoid = new HarmonyMethod(typeof(TrainingSpeedPatches), nameof(SkipWhenEnabledPrefix));
            var skipNull = new HarmonyMethod(typeof(TrainingSpeedPatches), nameof(SkipReturnNullPrefix));
            var skipTask = new HarmonyMethod(typeof(TrainingSpeedPatches), nameof(SkipCompletedTaskPrefix));
            var skipFalse = new HarmonyMethod(typeof(TrainingSpeedPatches), nameof(SkipReturnFalsePrefix));

            // 1. Hitstop & ScreenShake (prevent 0.15-0.6s wall-clock freeze & Engine.TimeScale=1.0 reset).
            PatchAll(harmony, typeof(NHitStop), nameof(NHitStop.DoHitStop), PublicInstance, skipVoid);
            PatchAll(harmony, typeof(NScreenShake), nameof(NScreenShake.Shake), PublicInstance, skipVoid);
            PatchAll(harmony, typeof(NScreenShake), nameof(NScreenShake.Rumble), PublicInstance, skipVoid);
            PatchAll(harmony, typeof(NScreenShake), nameof(NScreenShake.AddTrauma), PublicInstance, skipVoid);

            // 2. Wall-clock anti-misclick cooldowns on card & treasure relic overlays.
            MethodInfo? chooseCardOpened = typeof(NChooseACardSelectionScreen).GetMethod(
                nameof(NChooseACardSelectionScreen.AfterOverlayOpened),
                PublicInstance);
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

            // 3. Cosmetic combat VFX, damage/heal popups, card-fly tweens, creature Spine anim waits, and audio.
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayFullScreenInCombat), PublicStatic, skipVoid);
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayOnSide), PublicStatic, skipVoid);
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayOnCreatureCenter), PublicStatic, skipVoid);
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayOnCreature), PublicStatic, skipVoid);
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayVfx), PublicStatic, skipVoid);
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayNonCombatVfx), PublicStatic, skipNull);

            PatchAll(harmony, typeof(NDamageNumVfx), nameof(NDamageNumVfx.Create), PublicStatic, skipNull);
            PatchAll(harmony, typeof(NHealNumVfx), nameof(NHealNumVfx.Create), PublicStatic, skipNull);
            PatchAll(harmony, typeof(NHitSparkVfx), nameof(NHitSparkVfx.Create), PublicStatic, skipNull);
            PatchAll(harmony, typeof(NCardTrailVfx), nameof(NCardTrailVfx.Create), PublicStatic, skipNull);
            PatchAll(harmony, typeof(NCardFlyShuffleVfx), nameof(NCardFlyShuffleVfx.Create), PublicStatic, skipNull);

            MethodInfo? cardFlyPlayAnim = typeof(NCardFlyVfx).GetMethod("PlayAnim", NonPublicInstance);
            if (cardFlyPlayAnim != null)
            {
                harmony.Patch(
                    cardFlyPlayAnim,
                    prefix: new HarmonyMethod(typeof(TrainingSpeedPatches), nameof(SkipCardFlyAnimPrefix)));
            }
            MethodInfo? cardFlyPowerPlayAnim = typeof(NCardFlyPowerVfx).GetMethod(nameof(NCardFlyPowerVfx.PlayAnim), PublicInstance);
            if (cardFlyPowerPlayAnim != null)
            {
                harmony.Patch(
                    cardFlyPowerPlayAnim,
                    prefix: new HarmonyMethod(typeof(TrainingSpeedPatches), nameof(SkipCardFlyPowerAnimPrefix)));
            }

            PatchAll(harmony, typeof(CreatureCmd), nameof(CreatureCmd.TriggerAnim), PublicStatic, skipTask);

            PatchAll(harmony, typeof(NRunMusicController), nameof(NRunMusicController.UpdateTrack), PublicInstance, skipVoid);
            PatchAll(harmony, typeof(NRunMusicController), nameof(NRunMusicController.UpdateAmbience), PublicInstance, skipVoid);
            PatchAll(harmony, typeof(NAudioManager), nameof(NAudioManager.PlayOneShot), PublicInstance, skipVoid);
            PatchAll(harmony, typeof(NAudioManager), nameof(NAudioManager.PlayLoop), PublicInstance, skipVoid);
            PatchAll(harmony, typeof(NAudioManager), nameof(NAudioManager.StopLoop), PublicInstance, skipVoid);
            PatchAll(harmony, typeof(NAudioManager), nameof(NAudioManager.SetParam), PublicInstance, skipVoid);

            // 4. Disable combat replay recording (latest.mcr) and redundant disk saves during headless RL training.
            MethodInfo? replayIsEnabledGetter = typeof(CombatReplayWriter).GetProperty(
                nameof(CombatReplayWriter.IsEnabled),
                PublicInstance)?.GetGetMethod();
            if (replayIsEnabledGetter != null)
            {
                harmony.Patch(replayIsEnabledGetter, prefix: skipFalse);
            }
            PatchAll(harmony, typeof(SaveManager), nameof(SaveManager.SaveRun), PublicInstance, skipTask);
            PatchAll(harmony, typeof(SaveManager), nameof(SaveManager.SaveRunHistory), PublicInstance, skipVoid);
            PatchAll(harmony, typeof(SaveManager), nameof(SaveManager.SaveProgressFile), PublicInstance, skipVoid);

            _harmony = harmony;
        }
        catch
        {
            // Never break worker startup if a future game update renames an internal visual hook.
        }
    }

    private static void PatchAll(
        Harmony harmony,
        Type targetType,
        string methodName,
        BindingFlags flags,
        HarmonyMethod prefix)
    {
        foreach (MethodInfo m in targetType.GetMethods(flags))
        {
            if (m.Name != methodName || m.IsGenericMethodDefinition)
            {
                continue;
            }
            try
            {
                harmony.Patch(m, prefix: prefix);
            }
            catch
            {
                // Ignore incompatible overloads gracefully.
            }
        }
    }

    private static bool SkipWhenEnabledPrefix() => !_enabled;

    private static bool SkipReturnFalsePrefix(ref bool __result)
    {
        if (!_enabled)
        {
            return true;
        }
        __result = false;
        return false;
    }

    private static bool SkipReturnNullPrefix(ref object? __result)
    {
        if (!_enabled)
        {
            return true;
        }
        __result = null;
        return false;
    }

    private static bool SkipCompletedTaskPrefix(ref Task __result)
    {
        if (!_enabled)
        {
            return true;
        }
        __result = Task.CompletedTask;
        return false;
    }

    private static bool SkipCardFlyAnimPrefix(NCardFlyVfx __instance, ref Task __result)
    {
        if (!_enabled)
        {
            return true;
        }
        try
        {
            var tcs = __instance.SwooshAwayCompletion ?? new TaskCompletionSource();
            CardFlySwooshProp?.SetValue(__instance, tcs);
            NCard? card = CardFlyCardField?.GetValue(__instance) as NCard;
            bool isAdding = CardFlyIsAddingField?.GetValue(__instance) is bool b && b;
            if (isAdding && card?.Model?.Pile != null)
            {
                card.Model.Pile.InvokeCardAddFinished();
            }
            tcs.TrySetResult();
            card?.QueueFreeSafely();
            __instance.QueueFreeSafely();
        }
        catch
        {
            // Keep fast path resilient to disposed nodes.
        }
        __result = Task.CompletedTask;
        return false;
    }

    private static bool SkipCardFlyPowerAnimPrefix(NCardFlyPowerVfx __instance, ref Task __result)
    {
        if (!_enabled)
        {
            return true;
        }
        try
        {
            __instance.CardNode?.QueueFreeSafely();
            __instance.QueueFreeSafely();
        }
        catch
        {
            // Keep fast path resilient to disposed nodes.
        }
        __result = Task.CompletedTask;
        return false;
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
