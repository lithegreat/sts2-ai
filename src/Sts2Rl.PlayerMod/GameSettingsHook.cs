using System;
using System.Reflection;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Nodes.Screens.Settings;
using Sts2Rl.Inference;
using Sts2Rl.SpireObs.Ui;

namespace Sts2AiAutoPlay;

/// <summary>
/// Defensively injects an "AI Copilot Settings" entry button into the game's native <see cref="NSettingsScreen"/>
/// so players can also configure the card/relic blacklist from the main menu before starting a run.
/// Fails silently if future game updates change internal scene nodes (the in-run HUD button remains unaffected).
/// </summary>
internal static class GameSettingsHook
{
    private const string HarmonyId = "sts2rl.autoplay.gamesettings";
    private const string EntryButtonName = "Sts2AiCopilotSettingsButton";

    private static readonly FieldInfo? ModdingBtnField =
        typeof(NSettingsScreen).GetField("_moddingScreenButton", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
    private static readonly FieldInfo? FeedbackBtnField =
        typeof(NSettingsScreen).GetField("_feedbackScreenButton", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);

    private static bool _installed;

    public static void Install()
    {
        if (_installed)
        {
            return;
        }
        _installed = true;
        try
        {
            var harmony = new Harmony(HarmonyId);
            MethodInfo? ready = AccessTools.Method(typeof(NSettingsScreen), nameof(NSettingsScreen._Ready));
            if (ready != null)
            {
                harmony.Patch(ready, postfix: new HarmonyMethod(typeof(GameSettingsHook), nameof(OnSettingsReadyPostfix)));
            }
            MethodInfo? opened = AccessTools.Method(typeof(NSettingsScreen), nameof(NSettingsScreen.OnSubmenuOpened));
            if (opened != null)
            {
                harmony.Patch(opened, postfix: new HarmonyMethod(typeof(GameSettingsHook), nameof(OnSettingsOpenedPostfix)));
            }
            MethodInfo? closed = AccessTools.Method(typeof(NSettingsScreen), nameof(NSettingsScreen.OnSubmenuClosed));
            if (closed != null)
            {
                harmony.Patch(closed, postfix: new HarmonyMethod(typeof(GameSettingsHook), nameof(OnSettingsClosedPostfix)));
            }
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2AiAutoPlay] GameSettingsHook install skipped: {ex.Message}");
        }
    }

    private static void OnSettingsReadyPostfix(NSettingsScreen __instance)
    {
        try
        {
            EnsureEntryButton(__instance);
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2AiAutoPlay] GameSettingsHook attach skipped: {ex.Message}");
        }
    }

    private static void OnSettingsOpenedPostfix(NSettingsScreen __instance)
    {
        try
        {
            Button? btn = EnsureEntryButton(__instance);
            if (btn != null && GodotObject.IsInstanceValid(btn))
            {
                RefreshButtonVisuals(btn);
            }
        }
        catch
        {
        }
    }

    private static void OnSettingsClosedPostfix()
    {
        try
        {
            SettingsOverlayPanel.Close();
        }
        catch
        {
        }
    }

    private static Button? EnsureEntryButton(NSettingsScreen screen)
    {
        if (!GodotObject.IsInstanceValid(screen))
        {
            return null;
        }

        Button? existing = FindExistingButton(screen);
        if (existing != null)
        {
            return existing;
        }

        Node? anchor = (ModdingBtnField?.GetValue(screen) as Node)
            ?? (FeedbackBtnField?.GetValue(screen) as Node);
        Node? host = anchor?.GetParent() ?? screen;
        if (host == null || !GodotObject.IsInstanceValid(host))
        {
            return null;
        }

        var btn = new Button
        {
            Name = EntryButtonName,
            CustomMinimumSize = new Vector2(176, 36),
            MouseDefaultCursorShape = Control.CursorShape.PointingHand
        };
        RefreshButtonVisuals(btn);
        btn.Pressed += () =>
        {
            SceneTree? tree = screen.GetTree();
            if (tree?.Root != null)
            {
                SettingsOverlayPanel.Open(tree.Root, PlayerAiMod.ActiveHudStyle, HudLocalization.DetectGameLanguage());
            }
        };

        if (host is BoxContainer)
        {
            host.AddChild(btn);
        }
        else
        {
            // Place cleanly near top-right of NSettingsScreen without overlapping central tabs.
            btn.SetAnchorsPreset(Control.LayoutPreset.TopRight);
            btn.OffsetLeft = -212f;
            btn.OffsetRight = -24f;
            btn.OffsetTop = 24f;
            btn.OffsetBottom = 62f;
            screen.AddChild(btn);
        }
        return btn;
    }

    private static Button? FindExistingButton(Node root)
    {
        Node? direct = root.FindChild(EntryButtonName, recursive: true, owned: false);
        return direct is Button b && GodotObject.IsInstanceValid(b) ? b : null;
    }

    private static void RefreshButtonVisuals(Button btn)
    {
        string lang = HudLocalization.DetectGameLanguage();
        HudStrings s = HudLocalization.For(lang);
        btn.Text = s.GameSettingsEntryButton;
        btn.TooltipText = s.SettingsTooltip;
        HudTheme.ApplyStepButtonStyle(btn, PlayerAiMod.ActiveHudStyle);
        btn.AddThemeFontSizeOverride("font_size", 13);
    }
}
