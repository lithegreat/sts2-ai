using System;
using System.Reflection;
using System.Threading.Tasks;
using HarmonyLib;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Nodes.Audio;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Nodes.Vfx;
using MegaCrit.Sts2.Core.Nodes.Vfx.Utilities;

namespace Sts2Rl.Bridge;

/// <summary>
/// Headless RL training-only Harmony patches that eliminate wall-clock visual delays,
/// hitstop TimeScale resets, cosmetic VFX/particles, screen shake, and audio updates.
/// Never loaded in Sts2AiAutoPlay.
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

            // 3. Cosmetic combat VFX, damage/heal popups, creature Spine anim waits, and music.
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayFullScreenInCombat), PublicStatic, skipVoid);
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayOnSide), PublicStatic, skipVoid);
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayOnCreatureCenter), PublicStatic, skipVoid);
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayOnCreature), PublicStatic, skipVoid);
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayVfx), PublicStatic, skipVoid);
            PatchAll(harmony, typeof(VfxCmd), nameof(VfxCmd.PlayNonCombatVfx), PublicStatic, skipNull);

            PatchAll(harmony, typeof(NDamageNumVfx), nameof(NDamageNumVfx.Create), PublicStatic, skipNull);
            PatchAll(harmony, typeof(NHealNumVfx), nameof(NHealNumVfx.Create), PublicStatic, skipNull);
            PatchAll(harmony, typeof(NHitSparkVfx), nameof(NHitSparkVfx.Create), PublicStatic, skipNull);

            PatchAll(harmony, typeof(CreatureCmd), nameof(CreatureCmd.TriggerAnim), PublicStatic, skipTask);

            PatchAll(harmony, typeof(NRunMusicController), nameof(NRunMusicController.UpdateTrack), PublicInstance, skipVoid);
            PatchAll(harmony, typeof(NRunMusicController), nameof(NRunMusicController.UpdateAmbience), PublicInstance, skipVoid);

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
