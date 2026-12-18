using System;
using System.Collections.Generic;
using System.Text;
using Godot;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.GameCore;
using Sts2Rl.Inference;

namespace Sts2AiAutoPlay;

public enum AiModMode
{
    Off = 0,
    Advisor = 1,
    AutoCombat = 2,
    AutoFullRun = 3,
}

/// <summary>
/// Programmatic Godot CanvasLayer HUD providing:
/// 1) Mode & Speed controls (synced with F8/F9/F10 hotkeys),
/// 2) Top-K recommended actions + probability bars + state value V,
/// 3) Floating probability badges projected onto on-screen cards/buttons/map nodes in Advisor mode.
/// </summary>
public sealed class AiModOverlay
{
    private readonly CanvasLayer _layer;
    private readonly PanelContainer _panel;
    private readonly VBoxContainer _bodyBox;
    private readonly Button _collapseBtn;
    private readonly Button _modeBtn;
    private readonly Button _speedBtn;
    private readonly Button _stepBtn;
    private readonly Button _guardBtn;
    private readonly Label _statusLabel;
    private readonly Label _recLabel;
    private readonly Control _badgeRoot;
    private readonly List<PanelContainer> _badgePool = new();

    private bool _collapsed;

    public event Action? ModeCycleRequested;
    public event Action? SpeedCycleRequested;
    public event Action? StepOnceRequested;
    public event Action? GuardToggleRequested;

    public AiModOverlay(Node parent)
    {
        _layer = new CanvasLayer
        {
            Name = "Sts2AiAutoPlayOverlay",
            Layer = 120
        };

        _badgeRoot = new Control
        {
            Name = "AdvisorBadges",
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        _badgeRoot.SetAnchorsPreset(Control.LayoutPreset.FullRect);
        _layer.AddChild(_badgeRoot);

        _panel = new PanelContainer
        {
            Name = "ControlPanel",
            MouseFilter = Control.MouseFilterEnum.Stop,
            CustomMinimumSize = new Vector2(280, 0)
        };
        var panelStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.08f, 0.09f, 0.13f, 0.88f),
            BorderColor = new Color(0.85f, 0.68f, 0.25f, 0.9f),
            BorderWidthTop = 2,
            BorderWidthBottom = 2,
            BorderWidthLeft = 2,
            BorderWidthRight = 2,
            CornerRadiusTopLeft = 6,
            CornerRadiusTopRight = 6,
            CornerRadiusBottomLeft = 6,
            CornerRadiusBottomRight = 6,
            ContentMarginLeft = 10,
            ContentMarginRight = 10,
            ContentMarginTop = 8,
            ContentMarginBottom = 8
        };
        _panel.AddThemeStyleboxOverride("panel", panelStyle);
        _panel.SetAnchorsPreset(Control.LayoutPreset.TopRight);
        _panel.OffsetLeft = -300;
        _panel.OffsetRight = -16;
        _panel.OffsetTop = 16;

        var rootBox = new VBoxContainer { CustomMinimumSize = new Vector2(260, 0) };
        rootBox.AddThemeConstantOverride("separation", 6);

        var header = new HBoxContainer();
        var title = new Label
        {
            Text = "STS2 AI [F7/F8/F9/F10]",
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill
        };
        title.AddThemeColorOverride("font_color", new Color(1.0f, 0.86f, 0.38f));
        title.AddThemeFontSizeOverride("font_size", 14);

        _collapseBtn = new Button
        {
            Text = "-",
            CustomMinimumSize = new Vector2(26, 24),
            FocusMode = Control.FocusModeEnum.None
        };
        _collapseBtn.Pressed += ToggleCollapse;
        header.AddChild(title);
        header.AddChild(_collapseBtn);
        rootBox.AddChild(header);

        _bodyBox = new VBoxContainer();
        _bodyBox.AddThemeConstantOverride("separation", 5);

        var controlsRow = new HBoxContainer();
        controlsRow.AddThemeConstantOverride("separation", 6);

        _modeBtn = new Button
        {
            Text = "Mode: OFF",
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            FocusMode = Control.FocusModeEnum.None
        };
        _modeBtn.Pressed += () => ModeCycleRequested?.Invoke();

        _speedBtn = new Button
        {
            Text = "0.45s",
            CustomMinimumSize = new Vector2(68, 0),
            FocusMode = Control.FocusModeEnum.None
        };
        _speedBtn.Pressed += () => SpeedCycleRequested?.Invoke();

        controlsRow.AddChild(_modeBtn);
        controlsRow.AddChild(_speedBtn);
        _bodyBox.AddChild(controlsRow);

        var toolsRow = new HBoxContainer();
        toolsRow.AddThemeConstantOverride("separation", 6);

        _stepBtn = new Button
        {
            Text = "Step [F7]",
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            FocusMode = Control.FocusModeEnum.None
        };
        _stepBtn.Pressed += () => StepOnceRequested?.Invoke();

        _guardBtn = new Button
        {
            Text = "Guard: ON",
            CustomMinimumSize = new Vector2(92, 0),
            FocusMode = Control.FocusModeEnum.None
        };
        _guardBtn.Pressed += () => GuardToggleRequested?.Invoke();

        toolsRow.AddChild(_stepBtn);
        toolsRow.AddChild(_guardBtn);
        _bodyBox.AddChild(toolsRow);

        _statusLabel = new Label
        {
            Text = "Idle (enter a run)",
            AutowrapMode = TextServer.AutowrapMode.WordSmart
        };
        _statusLabel.AddThemeFontSizeOverride("font_size", 12);
        _statusLabel.AddThemeColorOverride("font_color", new Color(0.78f, 0.84f, 0.92f));
        _bodyBox.AddChild(_statusLabel);

        _recLabel = new Label
        {
            Text = "",
            AutowrapMode = TextServer.AutowrapMode.WordSmart
        };
        _recLabel.AddThemeFontSizeOverride("font_size", 12);
        _recLabel.AddThemeColorOverride("font_color", new Color(0.95f, 0.95f, 0.95f));
        _bodyBox.AddChild(_recLabel);

        rootBox.AddChild(_bodyBox);
        _panel.AddChild(rootBox);
        _layer.AddChild(_panel);
        parent.AddChild(_layer);
    }

    public bool IsValid => GodotObject.IsInstanceValid(_layer);

    public void ToggleCollapse()
    {
        _collapsed = !_collapsed;
        _bodyBox.Visible = !_collapsed;
        _collapseBtn.Text = _collapsed ? "+" : "-";
    }

    public void UpdateHeader(AiModMode mode, float delaySec, bool guardEnabled, string status)
    {
        if (!IsValid) return;
        _modeBtn.Text = mode switch
        {
            AiModMode.Off => "Mode: OFF",
            AiModMode.Advisor => "Mode: ADVISOR",
            AiModMode.AutoCombat => "Mode: AUTO COMBAT",
            AiModMode.AutoFullRun => "Mode: AUTO FULL",
            _ => "Mode: ?"
        };
        _speedBtn.Text = $"{delaySec:0.00}s";
        _guardBtn.Text = guardEnabled ? "Guard: ON" : "Guard: OFF";
        _statusLabel.Text = status;
    }

    public void UpdateRecommendations(
        ProjectedDecisionState state,
        InferenceResult result,
        UxGuardResult guardResult,
        double inferMs,
        string modelTag,
        string alertBanner,
        bool showFloatingBadges)
    {
        if (!IsValid) return;

        int playerCount = state.Snapshot.Summary.PlayerCount;
        string mpTag = playerCount > 1 ? $" | Co-op {playerCount}P" : "";
        string modelSuffix = string.IsNullOrEmpty(modelTag) ? "" : $" | {modelTag}";
        string guardSuffix = guardResult.WasOverridden && !string.IsNullOrEmpty(guardResult.Reason)
            ? $" | Guard:{guardResult.Reason}"
            : "";
        string alertPrefix = string.IsNullOrEmpty(alertBanner) ? "" : $"{alertBanner}\n";
        string auxLine = result.HasAuxHeads
            ? $"\nWin {result.WinProbability * 100f:0.0}% | Est.HP {(int)MathF.Round(result.PredictedPostHpRatio * state.LocalPlayerMaxHp)}/{state.LocalPlayerMaxHp} | +{result.PredictedRemainingFloors:0.0}Fl"
            : "";
        _statusLabel.Text =
            $"{alertPrefix}{state.Snapshot.Summary.ScreenKind} | Fl {state.TotalFloor}{mpTag} | V={result.Value:+0.00;-0.00} ({inferMs:0.0}ms){modelSuffix}{guardSuffix}{auxLine}";

        var sb = new StringBuilder();
        var top = TopActions(guardResult.Probabilities, 5);
        for (int i = 0; i < top.Count; i++)
        {
            (int actionId, float prob) = top[i];
            string label = ActionFormatter.FormatAction(state, actionId);
            if (i > 0) sb.Append('\n');
            sb.Append($"{i + 1}. {label}  ({prob * 100f:0.0}%)");
        }
        _recLabel.Text = sb.ToString();

        if (!showFloatingBadges)
        {
            ClearBadges();
            return;
        }

        List<AnchorRecommendation> anchors = ActionFormatter.CollectAnchorBadges(
            state, guardResult.Probabilities, guardResult.BestAction);
        EnsureBadgePool(anchors.Count);

        for (int i = 0; i < _badgePool.Count; i++)
        {
            PanelContainer badge = _badgePool[i];
            if (i >= anchors.Count)
            {
                badge.Visible = false;
                continue;
            }

            AnchorRecommendation rec = anchors[i];
            Rect2 rect = rec.Anchor.GetGlobalRect();
            badge.Position = new Vector2(
                MathF.Max(4f, rect.Position.X + 4f),
                MathF.Max(4f, rect.Position.Y - 22f));
            var lbl = (Label)badge.GetChild(0);
            lbl.Text = rec.IsTop ? $"★ {rec.Probability * 100f:0}%" : $"{rec.Probability * 100f:0}%";
            lbl.AddThemeColorOverride(
                "font_color",
                rec.IsTop ? new Color(1.0f, 0.92f, 0.35f) : new Color(0.65f, 0.92f, 1.0f));
            badge.Visible = true;
        }
    }

    public void ClearRecommendations(string status)
    {
        if (!IsValid) return;
        _statusLabel.Text = status;
        _recLabel.Text = string.Empty;
        ClearBadges();
    }

    public void ClearBadges()
    {
        if (!IsValid) return;
        foreach (PanelContainer badge in _badgePool)
        {
            badge.Visible = false;
        }
    }

    private static List<(int ActionId, float Probability)> TopActions(float[] probabilities, int k)
    {
        var list = new List<(int ActionId, float Probability)>(16);
        for (int i = 0; i < probabilities.Length; i++)
        {
            if (probabilities[i] > 0f)
            {
                list.Add((i, probabilities[i]));
            }
        }
        list.Sort((a, b) => b.Probability.CompareTo(a.Probability));
        if (list.Count > k)
        {
            list.RemoveRange(k, list.Count - k);
        }
        return list;
    }

    private void EnsureBadgePool(int count)
    {
        while (_badgePool.Count < count)
        {
            var badge = new PanelContainer
            {
                MouseFilter = Control.MouseFilterEnum.Ignore,
                Visible = false
            };
            var style = new StyleBoxFlat
            {
                BgColor = new Color(0.05f, 0.07f, 0.11f, 0.85f),
                BorderColor = new Color(0.9f, 0.75f, 0.25f, 0.85f),
                BorderWidthTop = 1,
                BorderWidthBottom = 1,
                BorderWidthLeft = 1,
                BorderWidthRight = 1,
                CornerRadiusTopLeft = 4,
                CornerRadiusTopRight = 4,
                CornerRadiusBottomLeft = 4,
                CornerRadiusBottomRight = 4,
                ContentMarginLeft = 5,
                ContentMarginRight = 5,
                ContentMarginTop = 2,
                ContentMarginBottom = 2
            };
            badge.AddThemeStyleboxOverride("panel", style);

            var lbl = new Label { MouseFilter = Control.MouseFilterEnum.Ignore };
            lbl.AddThemeFontSizeOverride("font_size", 13);
            badge.AddChild(lbl);

            _badgeRoot.AddChild(badge);
            _badgePool.Add(badge);
        }
    }
}
