using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Potions;
using SpireAdvisor.Advisor;
using SpireAdvisor.Decisions;
using SpireHost.Driver;
using Sts2Rl.Inference;
using Sts2Rl.Inference.SpireNet;
using Sts2Rl.SpireObs;

namespace Sts2AiAutoPlay;

/// <summary>
/// Modern, draggable Godot CanvasLayer HUD providing:
/// 1) Draggable glassmorphic header with viewport clamping, double-click reset, opacity toggle &amp; layout persistence,
/// 2) Direct segmented mode switcher (OFF / ADV / CMBT / FULL) &amp; quick toolbar (Step / Speed / Tags),
/// 3) Structured KPI telemetry cards (Win %, Value, Est.HP, +Floors) &amp; dynamic Guard/Alert banner,
/// 4) Clickable Top-5 recommended action rows with probability fill bars,
/// 5) Tiered floating probability badges projected onto on-screen cards/buttons/map nodes.
/// Compact mode reduces the body to the top recommendation row (plus status and alert banners).
/// </summary>
public sealed class AiModOverlay
{
    private const float ExpandedWidth = 344f;
    private const float NarrowWidth = 248f;
    // Wider than the collapsed bar so the compact title bar fits mode, win rate and three buttons without resizing.
    private const float CompactWidth = 288f;
    private const float ViewportMargin = 14f;
    private const int MaxRecommendations = 5;

    private readonly CanvasLayer _layer;
    private readonly Control _badgeRoot;
    private readonly PanelContainer _panel;
    private readonly PanelContainer _headerPanel;
    private readonly Panel _statusDot;
    private readonly Label _titleLabel;
    private readonly PanelContainer _modeBadgePanel;
    private readonly Label _modeBadgeLabel;
    private readonly Button _opacityBtn;
    private readonly Button _compactBtn;
    private readonly Button _collapseBtn;

    private readonly MarginContainer _bodyMargin;
    private readonly PanelContainer _modeSwitcherPanel;
    private readonly HBoxContainer _toolRow;
    private readonly HBoxContainer _recHeaderRow;
    private readonly VBoxContainer _extraRowsBox;
    private readonly Button[] _modeButtons = new Button[4];
    private readonly Button _stepBtn;
    private readonly Button _speedBtn;
    private readonly Button _deltaBtn;
    private readonly Button _winBadgesBtn;
    private readonly Button _probBadgesBtn;

    private readonly PanelContainer _alertBannerPanel;
    private readonly Label _alertBannerLabel;
    private bool? _bannerStyleIsError;

    private readonly PanelContainer _idleCard;
    private readonly Label _idleStatusLabel;

    private readonly VBoxContainer _activeSection;
    private readonly HBoxContainer _kpiRow;
    private readonly KpiCardView _kpiWin;
    private readonly KpiCardView _kpiValue;
    private readonly KpiCardView _kpiHp;
    private readonly KpiCardView _kpiFloors;
    private readonly Label _metaLabel;
    private readonly Label _recHeadingLabel;
    private readonly Label _recHintLabel;
    private readonly Label _footerLabel;
    private readonly ActionRowView[] _actionRows = new ActionRowView[MaxRecommendations];

    private readonly List<PanelContainer> _badgePool = new();
    // What the badges are attached to; they follow these every frame (lists scroll, cards move on hover).
    private readonly List<SpireUiAnchor> _badgeAnchors = new();
    // From the last evaluation; _badgeAnchors adds the held card's or potion's targets to the screen's badges.
    private readonly List<SpireUiAnchor> _screenAnchors = new();
    private readonly List<TargetedAction> _targetedActions = new();
    private object? _heldModel;
    // Pulsing frames around the recommended controls, drawn under the badges.
    private readonly Control _frameRoot;
    private readonly List<InkFrame> _framePool = new();
    // Greyed looks for previews computed while a teammate's action is still resolving.
    private readonly StyleBoxFlat _badgeStylePreview;
    private bool _preview;
    // Look last applied to each pooled badge (-1 = none): theme overrides re-shape text even when unchanged.
    private readonly List<int> _badgeTiers = new();
    private readonly StyleBoxFlat _badgeStyleTop;
    private readonly StyleBoxFlat _badgeStyleSecondary;
    private readonly StyleBoxFlat _badgeStyleLow;

    private const string SettingsFileName = "hud_settings.json";

    private readonly ModStorage _storage;
    private readonly HudPreferences _prefs;

    private string _activeLang;
    private bool _isDragging;
    private bool _isPanelHovered;
    // Set after clicking the opacity button so the chosen level is visible while the cursor is still on the panel.
    private bool _isPreviewingOpacity;
    private float _currentAlpha = 1.0f;
    private Vector2 _dragGrabOffset;

    private AiModMode _currentMode = (AiModMode)(-1);
    private float _currentDelaySec = -1f;
    private bool _headerInitialized;
    private string _lastIdleStatus = string.Empty;
    private float _lastWinPct = float.NaN;
    private readonly WinRateDelta _winDelta = new();

    public event Action? ModeCycleRequested;
    public event Action<AiModMode>? ModeSelected;
    public event Action? SpeedCycleRequested;
    public event Action<int>? SpeedStepRequested;
    public event Action? StepOnceRequested;
    public event Action<int>? ActionSelected;

    public AiModOverlay(Node parent, ModStorage? storage = null)
    {
        _storage = storage ?? ModStorage.For(PlayerAiMod.ModId);
        _prefs = LoadPreferences(_storage);
        _activeLang = HudLocalization.DetectGameLanguage();
        HudStrings s = HudLocalization.For(_activeLang);

        _badgeStyleTop = HudTheme.CreateFloatingBadgeStyle(isTop: true, probability: 1f);
        _badgeStyleSecondary = HudTheme.CreateFloatingBadgeStyle(isTop: false, probability: 0.25f);
        _badgeStyleLow = HudTheme.CreateFloatingBadgeStyle(isTop: false, probability: 0.03f);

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
        _badgeStylePreview = HudTheme.CreatePreviewBadgeStyle();
        _frameRoot = new Control
        {
            Name = "HighlightFrames",
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        _badgeRoot.AddChild(_frameRoot);

        _panel = new PanelContainer
        {
            Name = "ControlPanel",
            MouseFilter = Control.MouseFilterEnum.Stop
        };
        _panel.SetAnchorsPreset(Control.LayoutPreset.TopLeft);

        var rootBox = new VBoxContainer();
        rootBox.AddThemeConstantOverride("separation", 0);

        // 1. Draggable Header Bar.
        _headerPanel = new PanelContainer
        {
            Name = "DragHeader",
            MouseFilter = Control.MouseFilterEnum.Stop,
            MouseDefaultCursorShape = Control.CursorShape.Move,
            TooltipText = s.HeaderDragTooltip
        };
        _headerPanel.GuiInput += OnHeaderGuiInput;

        var headerRow = new HBoxContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        headerRow.AddThemeConstantOverride("separation", 6);

        var gripLabel = new Label
        {
            Text = "::",
            MouseFilter = Control.MouseFilterEnum.Ignore,
            VerticalAlignment = VerticalAlignment.Center
        };
        gripLabel.AddThemeFontSizeOverride("font_size", 13);
        gripLabel.AddThemeColorOverride("font_color", HudTheme.TextMuted);
        headerRow.AddChild(gripLabel);

        var dotCenter = new CenterContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        _statusDot = new Panel
        {
            CustomMinimumSize = new Vector2(9, 9),
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        dotCenter.AddChild(_statusDot);
        headerRow.AddChild(dotCenter);

        _titleLabel = new Label
        {
            Text = s.Title,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            VerticalAlignment = VerticalAlignment.Center
        };
        _titleLabel.AddThemeFontSizeOverride("font_size", 13);
        _titleLabel.AddThemeColorOverride("font_color", HudTheme.TextPrimary);
        headerRow.AddChild(_titleLabel);

        _modeBadgePanel = new PanelContainer
        {
            MouseFilter = Control.MouseFilterEnum.Stop,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
            SizeFlagsHorizontal = Control.SizeFlags.ShrinkBegin,
            TooltipText = s.ModeBadgeTooltip
        };
        _modeBadgePanel.GuiInput += OnModeBadgeGuiInput;
        _modeBadgeLabel = new Label
        {
            Text = s.ModeDisplay(AiModMode.Advisor),
            MouseFilter = Control.MouseFilterEnum.Ignore,
            VerticalAlignment = VerticalAlignment.Center
        };
        _modeBadgeLabel.AddThemeFontSizeOverride("font_size", 11);
        _modeBadgePanel.AddChild(_modeBadgeLabel);
        headerRow.AddChild(_modeBadgePanel);

        var headerSpacer = new Control
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        headerRow.AddChild(headerSpacer);

        _opacityBtn = new Button
        {
            Text = HudPreferences.GetOpacityLabel(_prefs.OpacityLevel),
            CustomMinimumSize = new Vector2(40, 22),
            TooltipText = s.OpacityTooltip
        };
        HudTheme.ApplyButtonTheme(
            _opacityBtn,
            bg: HudTheme.ClickableBg,
            border: HudTheme.ClickableBorder,
            fontColor: HudTheme.TextPrimary,
            fontSize: 10,
            radius: 5,
            padX: 5,
            padY: 2);
        _opacityBtn.Pressed += CycleOpacity;
        headerRow.AddChild(_opacityBtn);

        _compactBtn = new Button
        {
            Text = s.CompactButton(_prefs.Compact),
            CustomMinimumSize = new Vector2(40, 22),
            TooltipText = s.CompactTooltip
        };
        HudTheme.ApplyButtonTheme(
            _compactBtn,
            bg: HudTheme.ClickableBg,
            border: HudTheme.ClickableBorder,
            fontColor: HudTheme.TextPrimary,
            fontSize: 10,
            radius: 5,
            padX: 5,
            padY: 2);
        _compactBtn.Pressed += ToggleCompact;
        headerRow.AddChild(_compactBtn);

        _collapseBtn = new Button
        {
            Text = _prefs.Collapsed ? "+" : "-",
            CustomMinimumSize = new Vector2(24, 22),
            TooltipText = s.CollapseTooltip
        };
        HudTheme.ApplyButtonTheme(
            _collapseBtn,
            bg: HudTheme.ClickableBg,
            border: HudTheme.ClickableBorder,
            fontColor: HudTheme.TextPrimary,
            fontSize: 12,
            radius: 5,
            padX: 4,
            padY: 1);
        _collapseBtn.Pressed += ToggleCollapse;
        headerRow.AddChild(_collapseBtn);

        _headerPanel.AddChild(headerRow);
        rootBox.AddChild(_headerPanel);

        // 2. Main Body Container.
        _bodyMargin = new MarginContainer
        {
            Visible = !_prefs.Collapsed
        };
        _bodyMargin.AddThemeConstantOverride("margin_left", 10);
        _bodyMargin.AddThemeConstantOverride("margin_right", 10);
        _bodyMargin.AddThemeConstantOverride("margin_top", 8);
        _bodyMargin.AddThemeConstantOverride("margin_bottom", 9);

        var bodyBox = new VBoxContainer();
        bodyBox.AddThemeConstantOverride("separation", 8);

        // 2a. Segmented Mode Switcher.
        _modeSwitcherPanel = new PanelContainer();
        _modeSwitcherPanel.AddThemeStyleboxOverride(
            "panel",
            HudTheme.CreateCardStyle(
                bg: new Color(0.045f, 0.058f, 0.095f, 0.90f),
                border: new Color(0.20f, 0.26f, 0.38f, 0.50f),
                radius: 8,
                padX: 3,
                padY: 3));

        var segRow = new HBoxContainer();
        segRow.AddThemeConstantOverride("separation", 3);
        for (int i = 0; i < 4; i++)
        {
            AiModMode targetMode = (AiModMode)i;
            var btn = new Button
            {
                Text = s.ModeShort(targetMode),
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
                TooltipText = s.ModeTooltip(targetMode)
            };
            btn.Pressed += () =>
            {
                if (ModeSelected != null)
                {
                    ModeSelected.Invoke(targetMode);
                }
                else
                {
                    ModeCycleRequested?.Invoke();
                }
            };
            _modeButtons[i] = btn;
            segRow.AddChild(btn);
        }
        _modeSwitcherPanel.AddChild(segRow);
        bodyBox.AddChild(_modeSwitcherPanel);

        // 2b. Quick Action Toolbar.
        _toolRow = new HBoxContainer();
        _toolRow.AddThemeConstantOverride("separation", 5);

        _stepBtn = new Button
        {
            Text = s.StepButton,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            TooltipText = s.StepTooltip
        };
        HudTheme.ApplyButtonTheme(
            _stepBtn,
            bg: new Color(0.14f, 0.36f, 0.58f, 0.92f),
            border: new Color(0.32f, 0.76f, 0.98f, 0.85f),
            fontColor: HudTheme.TextPrimary,
            fontSize: 11,
            radius: 7,
            padX: 8,
            padY: 5);
        _stepBtn.Pressed += () => StepOnceRequested?.Invoke();
        _toolRow.AddChild(_stepBtn);

        _speedBtn = new Button
        {
            Text = $"{HudPreferences.GetDelaySeconds(_prefs.DelayPresetIndex):0.00}s",
            CustomMinimumSize = new Vector2(56, 0),
            TooltipText = s.SpeedTooltip
        };
        HudTheme.ApplyButtonTheme(
            _speedBtn,
            bg: HudTheme.ClickableBg,
            border: HudTheme.ClickableBorder,
            fontColor: HudTheme.TextPrimary,
            fontSize: 11,
            radius: 7,
            padX: 6,
            padY: 5);
        _speedBtn.Pressed += () =>
        {
            if (SpeedStepRequested != null)
            {
                SpeedStepRequested.Invoke(1);
            }
            else
            {
                SpeedCycleRequested?.Invoke();
            }
        };
        _speedBtn.GuiInput += OnSpeedButtonGuiInput;
        _toolRow.AddChild(_speedBtn);

        _deltaBtn = new Button
        {
            CustomMinimumSize = new Vector2(48, 0),
            TooltipText = s.DeltaThresholdTooltip
        };
        HudTheme.ApplyButtonTheme(
            _deltaBtn,
            bg: HudTheme.ClickableBg,
            border: HudTheme.ClickableBorder,
            fontColor: HudTheme.TextPrimary,
            fontSize: 11,
            radius: 7,
            padX: 6,
            padY: 5);
        _deltaBtn.Pressed += () => StepDeltaThreshold(1);
        _deltaBtn.GuiInput += OnDeltaButtonGuiInput;
        RefreshDeltaButtonText();
        _toolRow.AddChild(_deltaBtn);

        _winBadgesBtn = new Button { CustomMinimumSize = new Vector2(48, 0) };
        _winBadgesBtn.Pressed += () => ToggleBadges(winRate: true);
        _toolRow.AddChild(_winBadgesBtn);

        _probBadgesBtn = new Button { CustomMinimumSize = new Vector2(48, 0) };
        _probBadgesBtn.Pressed += () => ToggleBadges(winRate: false);
        _toolRow.AddChild(_probBadgesBtn);

        bodyBox.AddChild(_toolRow);

        _alertBannerPanel = new PanelContainer
        {
            Visible = false
        };
        _alertBannerLabel = new Label
        {
            AutowrapMode = TextServer.AutowrapMode.WordSmart
        };
        _alertBannerLabel.AddThemeFontSizeOverride("font_size", 11);
        _alertBannerPanel.AddChild(_alertBannerLabel);

        // 2d. Idle / Waiting / Error Status Card.
        _idleCard = new PanelContainer();
        _idleCard.AddThemeStyleboxOverride("panel", HudTheme.CreateInfoStyle(radius: 8, padX: 10, padY: 8));
        _idleStatusLabel = new Label
        {
            Text = s.StatusWaiting,
            AutowrapMode = TextServer.AutowrapMode.WordSmart
        };
        _idleStatusLabel.AddThemeFontSizeOverride("font_size", 12);
        _idleStatusLabel.AddThemeColorOverride("font_color", HudTheme.TextSecondary);
        _idleCard.AddChild(_idleStatusLabel);
        bodyBox.AddChild(_idleCard);

        // 2e. Active Telemetry + Top-5 Recommendations Section.
        _activeSection = new VBoxContainer
        {
            Visible = false
        };
        _activeSection.AddThemeConstantOverride("separation", 7);

        _kpiRow = new HBoxContainer();
        _kpiRow.AddThemeConstantOverride("separation", 5);
        _kpiWin = new KpiCardView(s.KpiWin);
        _kpiValue = new KpiCardView(s.KpiValue);
        _kpiHp = new KpiCardView(s.KpiEstHp);
        _kpiFloors = new KpiCardView(s.KpiRemFloors);
        _kpiRow.AddChild(_kpiWin.Root);
        _kpiRow.AddChild(_kpiValue.Root);
        _kpiRow.AddChild(_kpiHp.Root);
        _kpiRow.AddChild(_kpiFloors.Root);
        _activeSection.AddChild(_kpiRow);

        _metaLabel = new Label
        {
            ClipText = true,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis
        };
        _metaLabel.AddThemeFontSizeOverride("font_size", 11);
        _metaLabel.AddThemeColorOverride("font_color", HudTheme.TextMuted);
        _activeSection.AddChild(_metaLabel);

        _recHeaderRow = new HBoxContainer();
        _recHeadingLabel = new Label
        {
            Text = s.RecHeading,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill
        };
        _recHeadingLabel.AddThemeFontSizeOverride("font_size", 10);
        _recHeadingLabel.AddThemeColorOverride("font_color", HudTheme.TextMuted);
        _recHintLabel = new Label
        {
            Text = s.RecHint
        };
        _recHintLabel.AddThemeFontSizeOverride("font_size", 10);
        _recHintLabel.AddThemeColorOverride("font_color", new Color(0.45f, 0.56f, 0.72f, 0.85f));
        _recHeaderRow.AddChild(_recHeadingLabel);
        _recHeaderRow.AddChild(_recHintLabel);
        _activeSection.AddChild(_recHeaderRow);

        var recListBox = new VBoxContainer();
        recListBox.AddThemeConstantOverride("separation", 4);
        _extraRowsBox = new VBoxContainer();
        _extraRowsBox.AddThemeConstantOverride("separation", 4);
        for (int i = 0; i < MaxRecommendations; i++)
        {
            var row = new ActionRowView(i + 1, actionId => ActionSelected?.Invoke(actionId));
            _actionRows[i] = row;
            (i == 0 ? recListBox : _extraRowsBox).AddChild(row.Root);
        }
        recListBox.AddChild(_extraRowsBox);
        _activeSection.AddChild(recListBox);
        bodyBox.AddChild(_activeSection);
        // Below the recommendations, so that a banner coming and going never moves the row to click.
        bodyBox.AddChild(_alertBannerPanel);

        // 2f. Subtle hotkey footer.
        _footerLabel = new Label
        {
            Text = s.FooterHint,
            HorizontalAlignment = HorizontalAlignment.Center,
            ClipText = true,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis
        };
        _footerLabel.AddThemeFontSizeOverride("font_size", 10);
        _footerLabel.AddThemeColorOverride("font_color", new Color(0.45f, 0.52f, 0.64f, 0.82f));
        bodyBox.AddChild(_footerLabel);

        _bodyMargin.AddChild(bodyBox);
        rootBox.AddChild(_bodyMargin);
        _panel.AddChild(rootBox);
        _layer.AddChild(_panel);
        parent.AddChild(_layer);

        ApplyBadgesButtonStyles();
        ApplyLayoutMode();
        ApplyPanelOpacity();
        UpdateHeader(AiModMode.Advisor, 0.45f, s.StatusWaiting);

        try
        {
            LocManager.Instance?.SubscribeToLocaleChange(OnLocaleChanged);
        }
        catch
        {
            // Fallback polling in Tick() still catches locale changes.
        }

        Viewport? viewport = _layer.GetViewport();
        if (viewport != null)
        {
            viewport.SizeChanged += OnViewportSizeChanged;
        }
        Callable.From(ApplyInitialPosition).CallDeferred();
    }

    public bool IsValid => GodotObject.IsInstanceValid(_layer);

    private bool ShowWinRateBadges => _prefs.ShowWinRateBadges ?? _prefs.ShowFloatingBadges;

    public int SavedDelayPresetIndex => _prefs.DelayPresetIndex;

    public void SaveDelayPresetIndex(int index)
    {
        int normalized = HudPreferences.NormalizeDelayPresetIndex(index);
        if (_prefs.DelayPresetIndex == normalized)
        {
            return;
        }
        _prefs.DelayPresetIndex = normalized;
        SavePreferences();
    }

    public void SetVisible(bool visible)
    {
        if (!IsValid) return;
        if (_layer.Visible == visible)
        {
            return;
        }

        _layer.Visible = visible;
        if (!visible)
        {
            if (_isDragging)
            {
                _isDragging = false;
                UpdateDragVisuals();
            }
            ClearBadges();
        }
        else
        {
            SyncLanguageIfNeeded();
            Callable.From(ResetAndClampLayout).CallDeferred();
        }
    }

    /// <summary>
    /// Lightweight per-frame visual sync: keeps hover opacity flicker-free across child buttons,
    /// syncs language changes automatically, and safely recovers from lost mouse-up events while dragging.
    /// </summary>
    public void Tick()
    {
        if (!IsValid || !_layer.Visible) return;

        SyncLanguageIfNeeded();

        if (_isDragging && !Input.IsMouseButtonPressed(MouseButton.Left))
        {
            FinishDrag();
        }

        object? held = _targetedActions.Count > 0 ? SpireUiAnchors.HeldModel() : null;
        if (held != _heldModel)
        {
            _heldModel = held;
            RenderBadges();
        }
        else if (_badgeAnchors.Count > 0)
        {
            PlaceBadges();
        }

        // The panel does not shrink by itself once something in it is hidden, and wrapped banner text can
        // first be measured far too tall.
        Vector2 excess = _panel.Size - _panel.GetCombinedMinimumSize();
        if (excess.X > 0.5f || excess.Y > 0.5f)
        {
            _panel.ResetSize();
        }

        Rect2 panelRect = _panel.GetGlobalRect();
        bool hovered = panelRect.HasPoint(_panel.GetGlobalMousePosition());
        _isPanelHovered = hovered;
        _isPreviewingOpacity &= hovered;

        float targetAlpha = TargetPanelAlpha;
        if (MathF.Abs(_currentAlpha - targetAlpha) > 0.005f)
        {
            _currentAlpha = Mathf.Lerp(_currentAlpha, targetAlpha, 0.22f);
            if (MathF.Abs(_currentAlpha - targetAlpha) <= 0.01f)
            {
                _currentAlpha = targetAlpha;
            }
            _panel.Modulate = new Color(1f, 1f, 1f, _currentAlpha);
        }
    }

    public void SetDecisionTransition(string status)
    {
        if (!IsValid) return;
        // Choosing a Mend target reads as a transition, so the held item's targets stay.
        _screenAnchors.Clear();
        RenderBadges();
        if (_activeSection.Visible)
        {
            _metaLabel.Text = status;
            _stepBtn.Disabled = true;
            for (int i = 0; i < MaxRecommendations; i++)
            {
                _actionRows[i].SetInteractive(false);
            }
        }
        else
        {
            ClearRecommendations(status);
        }
    }

    public void ToggleCollapse()
    {
        if (!IsValid) return;
        _prefs.Collapsed = !_prefs.Collapsed;
        _headerPanel.AddThemeStyleboxOverride("panel", HudTheme.CreateHeaderStyle(_isDragging, _prefs.Collapsed));
        ApplyLayoutMode();
        RefreshCompactBadgeText();
        SavePreferences();
        Callable.From(ResetAndClampLayout).CallDeferred();
    }

    private void ToggleCompact()
    {
        if (!IsValid) return;
        _prefs.Compact = !_prefs.Compact;
        ApplyLayoutMode();
        RefreshCompactBadgeText();
        SavePreferences();
        Callable.From(ResetAndClampLayout).CallDeferred();
    }

    private float PanelWidth => _prefs.Collapsed ? NarrowWidth : _prefs.Compact ? CompactWidth : ExpandedWidth;

    private void ApplyLayoutMode()
    {
        bool full = !_prefs.Compact;
        // The collapsed title bar looks the same in both layouts.
        _titleLabel.Visible = full || _prefs.Collapsed;
        _compactBtn.Visible = !_prefs.Collapsed;
        _compactBtn.Text = HudLocalization.For(_activeLang).CompactButton(_prefs.Compact);
        _collapseBtn.Text = _prefs.Collapsed ? "+" : "-";

        _bodyMargin.Visible = !_prefs.Collapsed;
        _modeSwitcherPanel.Visible = full;
        _toolRow.Visible = full;
        _kpiRow.Visible = full;
        _metaLabel.Visible = full;
        _recHeaderRow.Visible = full;
        _extraRowsBox.Visible = full;
        _footerLabel.Visible = full;

        _panel.CustomMinimumSize = new Vector2(PanelWidth, 0);
    }

    public void UpdateHeader(AiModMode mode, float delaySec, string status)
    {
        if (!IsValid) return;

        bool modeChanged = !_headerInitialized || _currentMode != mode;
        bool delayChanged = !_headerInitialized || MathF.Abs(_currentDelaySec - delaySec) > 0.001f;

        if (modeChanged)
        {
            _currentMode = mode;
            Color accent = HudTheme.GetModeAccent(mode);
            _statusDot.AddThemeStyleboxOverride("panel", HudTheme.CreateStatusDotStyle(accent));
            _modeBadgePanel.AddThemeStyleboxOverride("panel", HudTheme.CreatePillStyle(accent));
            _modeBadgeLabel.AddThemeColorOverride("font_color", accent.Lightened(0.28f));
            _panel.AddThemeStyleboxOverride("panel", HudTheme.CreateMainPanelStyle(accent, _isDragging));
            _headerPanel.AddThemeStyleboxOverride("panel", HudTheme.CreateHeaderStyle(_isDragging, _prefs.Collapsed));

            for (int i = 0; i < 4; i++)
            {
                HudTheme.ApplySegmentedModeStyle(_modeButtons[i], (AiModMode)i, (AiModMode)i == mode);
            }
            RefreshCompactBadgeText();
        }

        if (delayChanged)
        {
            _currentDelaySec = delaySec;
            _speedBtn.Text = $"{delaySec:0.00}s";
        }

        _headerInitialized = true;

        if (!string.IsNullOrEmpty(status) && !string.Equals(_lastIdleStatus, status, StringComparison.Ordinal))
        {
            _lastIdleStatus = status;
            _idleStatusLabel.Text = status;
            bool isErr = status.Contains("error", StringComparison.OrdinalIgnoreCase)
                || status.Contains("Missing", StringComparison.OrdinalIgnoreCase)
                || status.Contains("Failed", StringComparison.OrdinalIgnoreCase);
            _idleStatusLabel.AddThemeColorOverride("font_color", isErr ? HudTheme.AccentDanger : HudTheme.TextSecondary);
        }
    }

    public void UpdateSpireNetRecommendations(
        Decision decision,
        SpireNetPrediction pred,
        int totalFloor,
        int playerMaxHp,
        int playerCount,
        double inferMs,
        string modelTag,
        string alertBanner,
        bool showFloatingBadges,
        bool alertIsError = true,
        int localSeat = -1,
        ulong stateKey = 0,
        IReadOnlyDictionary<int, WinForecast>? forecast = null,
        bool preview = false)
    {
        if (!IsValid) return;

        SyncLanguageIfNeeded();
        HudStrings s = HudLocalization.For(_activeLang);

        bool wasActive = _activeSection.Visible;
        _idleCard.Visible = false;
        _activeSection.Visible = true;
        _preview = preview;
        _stepBtn.Disabled = preview;
        _kpiRow.Modulate = preview ? new Color(1f, 1f, 1f, 0.58f) : Colors.White;

        if (preview)
        {
            bool alerting = !string.IsNullOrEmpty(alertBanner);
            ShowBanner(alerting ? $"{s.StatusTeammateActing}\n{alertBanner}" : s.StatusTeammateActing,
                isError: alerting && alertIsError);
        }
        else if (!string.IsNullOrEmpty(alertBanner))
        {
            ShowBanner(alertBanner, isError: alertIsError);
        }
        else
        {
            _alertBannerPanel.Visible = false;
        }

        // Forced single-action steps skip inference (NaN value): keep the last real evaluation.
        bool evaluated = float.IsFinite(pred.Value);
        if (evaluated)
        {
            _kpiValue.SetValue($"{pred.Value:+0.00;-0.00}", HudTheme.GetValueColor(pred.Value, _activeLang));
            // Some co-op models have no usable win probability / floors forecast (NaN).
            if (float.IsFinite(pred.WinProbability))
            {
                float winPct = Math.Clamp(pred.WinProbability, 0f, 1f);
                _kpiWin.SetValue($"{winPct * 100f:0.0}%", HudTheme.GetWinRateColor(winPct, _activeLang));
                _kpiFloors.SetValue(s.FormatRemFloors(MathF.Max(0f, pred.PredictedRemainingFloors)), HudTheme.AccentAdvisor);
                _lastWinPct = winPct;
                if (!preview)
                {
                    _winDelta.Observe(winPct, stateKey);
                }
                _kpiWin.SetDelta(ShownWinDelta, _activeLang);
            }
            else
            {
                _kpiWin.SetValue("-", HudTheme.TextPrimary);
                _kpiFloors.SetValue("-", HudTheme.TextPrimary);
                _lastWinPct = float.NaN;
                ResetWinDelta();
            }
        }
        RefreshCompactBadgeText();
        _kpiWin.SetCaption(s.KpiWin);
        _kpiValue.SetCaption(s.KpiValue);
        _kpiFloors.SetCaption(s.KpiRemFloors);

        if (decision.Kind == DecisionKind.Combat && playerMaxHp > 0 && float.IsFinite(pred.PredictedPostHpRatio))
        {
            float hpRatio = Math.Clamp(pred.PredictedPostHpRatio, 0f, 1f);
            int estHp = (int)MathF.Round(hpRatio * playerMaxHp);
            _kpiHp.SetCaption(s.KpiEstHp);
            _kpiHp.SetValue($"{estHp}/{playerMaxHp}", HudTheme.GetWinRateColor(hpRatio, _activeLang));
        }
        else if (evaluated || decision.Kind != DecisionKind.Combat)
        {
            _kpiHp.SetCaption(s.KpiFloor);
            _kpiHp.SetValue(s.FormatFloorShort(totalFloor), HudTheme.GoldAccent);
        }

        string mpPart = playerCount > 1 ? $" · {s.FormatCoop(playerCount)}" : string.Empty;
        string modelPart = string.IsNullOrEmpty(modelTag) ? string.Empty : $" · {modelTag}";
        string latencyPart = evaluated && inferMs > 0 ? $" · {inferMs:0.0}ms" : string.Empty;
        _metaLabel.Text = $"{Labels.Kind(decision.Kind)} · {s.FormatFloorShort(totalFloor)}{mpPart}{modelPart}{latencyPart}";
        _metaLabel.TooltipText = _metaLabel.Text;

        List<(int ActionId, float Probability)> top = TopActions(pred.Probabilities, MaxRecommendations);
        for (int i = 0; i < MaxRecommendations; i++)
        {
            if (i < top.Count && top[i].ActionId < decision.Actions.Count)
            {
                (int actionId, float prob) = top[i];
                string label = Labels.Of(decision, actionId);
                bool isBest = actionId == pred.BestAction || (i == 0 && pred.BestAction < 0);
                WinForecast? predicted = forecast != null && forecast.TryGetValue(actionId, out WinForecast d) ? d : null;
                _actionRows[i].Bind(actionId, label, prob, isBest, s, predicted, _activeLang);
                if (preview)
                {
                    _actionRows[i].SetInteractive(false);
                }
            }
            else
            {
                _actionRows[i].HideRow();
            }
        }

        if (!wasActive)
        {
            Callable.From(ResetAndClampLayout).CallDeferred();
        }

        if (!showFloatingBadges || (!_prefs.ShowFloatingBadges && !ShowWinRateBadges))
        {
            ClearBadges();
            return;
        }

        int effectiveSeat = localSeat >= 0 ? localSeat : (decision.ActingSeat >= 0 ? decision.ActingSeat : -1);
        _screenAnchors.Clear();
        _screenAnchors.AddRange(
            SpireUiAnchors.Collect(decision, pred.Probabilities, pred.BestAction, effectiveSeat, forecast));
        _targetedActions.Clear();
        _targetedActions.AddRange(
            SpireUiAnchors.CollectTargeted(decision, pred.Probabilities, effectiveSeat, forecast));
        RenderBadges();
    }

    private void RenderBadges()
    {
        bool probability = _prefs.ShowFloatingBadges;
        bool winRate = ShowWinRateBadges;
        IEnumerable<SpireUiAnchor> anchors = _heldModel == null
            ? _screenAnchors
            : _screenAnchors.Concat(SpireUiAnchors.ForTargets(_targetedActions, _heldModel));
        _badgeAnchors.Clear();
        _badgeAnchors.AddRange(anchors.Where(a => probability || (winRate && a.Forecast != null)));
        EnsureBadgePool(_badgeAnchors.Count);

        for (int i = 0; i < _badgeAnchors.Count; i++)
        {
            PanelContainer badge = _badgePool[i];
            SpireUiAnchor rec = _badgeAnchors[i];
            StyleBoxFlat badgeStyle = rec.IsTop
                ? _badgeStyleTop
                : (rec.Probability >= 0.10f ? _badgeStyleSecondary : _badgeStyleLow);
            var lbl = (Label)badge.GetChild(0).GetChild(0);
            string percent = $"{rec.Probability * 100f:0}%";
            if (rec.Discard && rec.Control is NPotionHolder)
            {
                // The potion's icon also stands for using it, so the action has to be named.
                percent = HudLocalization.For(_activeLang).FormatForecastDiscard(percent);
            }
            lbl.Text = rec.IsTop ? $"★ {percent}" : percent;
            lbl.Visible = probability;
            var forecastLabel = (Label)badge.GetChild(0).GetChild(1);
            SetForecast(forecastLabel, winRate ? rec.Forecast : null, _activeLang);
            if (_preview && forecastLabel.Visible)
            {
                forecastLabel.AddThemeColorOverride("font_color", HudTheme.TextMuted);
            }
            int tier = rec.IsTop ? 2 : (rec.Probability >= 0.10f ? 1 : 0);
            if (_preview)
            {
                badgeStyle = _badgeStylePreview;
                tier += 3;
            }
            if (_badgeTiers[i] != tier)
            {
                _badgeTiers[i] = tier;
                badge.AddThemeStyleboxOverride("panel", badgeStyle);
                lbl.AddThemeFontSizeOverride("font_size", rec.IsTop ? 13 : 12);
                lbl.AddThemeColorOverride(
                    "font_color",
                    _preview ? HudTheme.TextSecondary
                        : rec.IsTop
                        ? new Color(1.00f, 0.93f, 0.42f)
                        : (rec.Probability >= 0.10f ? new Color(0.70f, 0.92f, 1.00f) : HudTheme.TextSecondary));
            }
        }
        PlaceBadges();
    }

    private void PlaceBadges()
    {
        Vector2 viewportSize = GetViewportSize();
        var viewport = new Rect2(Vector2.Zero, viewportSize);
        float pulse = 0.65f + 0.35f * MathF.Sin(Time.GetTicksMsec() * 0.005f);
        int frames = 0;
        for (int i = 0; i < _badgePool.Count; i++)
        {
            PanelContainer badge = _badgePool[i];
            if (i >= _badgeAnchors.Count
                || !SpireUiAnchors.TryLocate(_badgeAnchors[i], viewport, out Rect2 rect, out float areaTop))
            {
                badge.Visible = false;
                continue;
            }

            SpireUiAnchor rec = _badgeAnchors[i];
            // Pooled controls keep their largest size unless told to shrink back to the current content.
            badge.ResetSize();
            Vector2 badgeSize = badge.GetCombinedMinimumSize();
            float bw = MathF.Max(46f, badgeSize.X);
            float bh = MathF.Max(22f, badgeSize.Y);
            if (rec.IsTop && _prefs.ShowFloatingBadges)
            {
                PlaceFrame(frames++, rec, rect, pulse);
            }
            if (rec.Target)
            {
                // Inside the top of the creature: intents sit above it and the health bar below.
                (float tx, float ty) = HudGeometry.ClampPosition(rect.GetCenter().X - bw / 2f, rect.Position.Y + 4f,
                    viewportSize.X, viewportSize.Y, bw, bh, margin: 4f);
                badge.Position = new Vector2(tx, ty);
                badge.Visible = true;
                continue;
            }
            BadgePlacement placement = rec.Below ? BadgePlacement.Below
                : rec.PreferLeft ? BadgePlacement.LeftCenter
                : BadgePlacement.AboveLeft;
            (float bx, float by) = HudGeometry.ClampBadgePosition(
                rect.Position.X,
                rect.Position.Y,
                rect.Size.X,
                rect.Size.Y,
                bw,
                bh,
                viewportSize.X,
                viewportSize.Y,
                placement);
            // A card partly scrolled out keeps its badge inside the list, not over the screen's header.
            badge.Position = new Vector2(bx, MathF.Max(by, areaTop));
            badge.Visible = true;
        }
        HideFrames(from: frames);
    }

    private void PlaceFrame(int index, in SpireUiAnchor rec, Rect2 rect, float pulse)
    {
        if (index == _framePool.Count)
        {
            _framePool.Add(new InkFrame());
        }
        else if (!GodotObject.IsInstanceValid(_framePool[index].Root))
        {
            // It was freed along with the hand card it was attached to.
            _framePool[index] = new InkFrame();
        }
        InkFrame ink = _framePool[index];
        Control frame = ink.Root;

        // Hand cards overlap, so their frame joins the card's own node and the cards on top cover it too.
        var holder = rec.Control.GetParent() as NHandCardHolder;
        Node parent = holder ?? (Node)_frameRoot;
        if (frame.GetParent() != parent)
        {
            frame.GetParent()?.RemoveChild(frame);
            parent.AddChild(frame);
        }
        else if (holder != null && frame.GetIndex() != holder.GetChildCount() - 1)
        {
            holder.MoveChild(frame, -1);
        }

        var padding = new Vector2(6f, 6f);
        if (holder != null)
        {
            frame.Rotation = 0f;
            frame.Position = rec.Control.Position - padding;
        }
        else
        {
            // The global rect starts at the control's rotated corner but keeps the unrotated size.
            float rotation = rec.Control.GetGlobalTransform().Rotation;
            frame.Rotation = rotation;
            frame.Position = rect.Position - padding.Rotated(rotation);
        }
        Color color = _preview ? HudTheme.TextMuted : rec.Discard ? HudTheme.AccentDanger : HudTheme.GoldAccent;
        ink.Draw((holder != null ? rec.Control.Size : rect.Size) + padding * 2f, color);
        frame.Modulate = new Color(1f, 1f, 1f, _preview ? 0.8f : pulse);
        frame.Visible = true;
    }

    private void HideFrames(int from)
    {
        for (int i = from; i < _framePool.Count; i++)
        {
            Control root = _framePool[i].Root;
            if (!GodotObject.IsInstanceValid(root))
            {
                continue;
            }
            root.Visible = false;
            if (GodotObject.IsInstanceValid(_frameRoot) && root.GetParent() != _frameRoot)
            {
                root.GetParent()?.RemoveChild(root);
                _frameRoot.AddChild(root);
            }
        }
    }

    public void ClearRecommendations(string status)
    {
        if (!IsValid) return;

        bool wasActive = _activeSection.Visible;
        _activeSection.Visible = false;
        _alertBannerPanel.Visible = false;
        _idleCard.Visible = true;
        _stepBtn.Disabled = _currentMode == AiModMode.Off;

        if (!string.Equals(_lastIdleStatus, status, StringComparison.Ordinal))
        {
            _lastIdleStatus = status;
            _idleStatusLabel.Text = status;
            bool isErr = status.Contains("error", StringComparison.OrdinalIgnoreCase)
                || status.Contains("Missing", StringComparison.OrdinalIgnoreCase)
                || status.Contains("Failed", StringComparison.OrdinalIgnoreCase);
            _idleStatusLabel.AddThemeColorOverride("font_color", isErr ? HudTheme.AccentDanger : HudTheme.TextSecondary);
        }

        RefreshCompactBadgeText();

        for (int i = 0; i < MaxRecommendations; i++)
        {
            _actionRows[i].HideRow();
        }

        ClearBadges();

        if (wasActive)
        {
            Callable.From(ResetAndClampLayout).CallDeferred();
        }
    }

    public void ResetEvaluation()
    {
        if (!IsValid) return;
        _kpiWin.SetValue("-", HudTheme.TextPrimary);
        _kpiValue.SetValue("-", HudTheme.TextPrimary);
        _kpiHp.SetValue("-", HudTheme.TextPrimary);
        _kpiFloors.SetValue("-", HudTheme.TextPrimary);
        _lastWinPct = float.NaN;
        ResetWinDelta();
        RefreshCompactBadgeText();
    }

    /// <summary>Drops the comparison baseline, e.g. after the AI was paused and many steps went unevaluated.</summary>
    public void ResetWinDelta()
    {
        if (!IsValid) return;
        _winDelta.Reset();
        _kpiWin.SetDelta(float.NaN, _activeLang);
    }

    public void ClearBadges()
    {
        if (!IsValid) return;
        _badgeAnchors.Clear();
        _screenAnchors.Clear();
        _targetedActions.Clear();
        _heldModel = null;
        HideFrames(from: 0);
        foreach (PanelContainer badge in _badgePool)
        {
            badge.Visible = false;
        }
    }

    private void ShowBanner(string text, bool isError)
    {
        if (_bannerStyleIsError != isError)
        {
            _bannerStyleIsError = isError;
            Color bg = isError
                ? new Color(0.32f, 0.08f, 0.11f, 0.90f)
                : new Color(0.28f, 0.21f, 0.06f, 0.88f);
            Color border = isError
                ? new Color(0.96f, 0.36f, 0.42f, 0.88f)
                : new Color(0.96f, 0.74f, 0.22f, 0.80f);
            Color fg = isError
                ? new Color(1.00f, 0.84f, 0.86f)
                : new Color(1.00f, 0.93f, 0.68f);

            _alertBannerPanel.AddThemeStyleboxOverride("panel", HudTheme.CreateCardStyle(bg, border, radius: 6, padX: 8, padY: 4));
            _alertBannerLabel.AddThemeColorOverride("font_color", fg);
        }
        _alertBannerLabel.Text = text;
        _alertBannerPanel.Visible = true;
    }

    private void RefreshCompactBadgeText()
    {
        HudStrings s = HudLocalization.For(_activeLang);
        if ((_prefs.Collapsed || _prefs.Compact) && _activeSection.Visible && float.IsFinite(_lastWinPct))
        {
            _modeBadgeLabel.Text = $"{s.ModeShort(_currentMode)} · {s.CompactWin(_lastWinPct)}";
            if (float.IsFinite(ShownWinDelta))
            {
                _modeBadgeLabel.Text += $" {FormatDelta(ShownWinDelta)}";
            }
        }
        else
        {
            _modeBadgeLabel.Text = s.ModeDisplay(_currentMode);
        }
    }

    private void OnLocaleChanged()
    {
        if (!IsValid) return;
        Callable.From(SyncLanguageIfNeeded).CallDeferred();
    }

    private void SyncLanguageIfNeeded()
    {
        if (!IsValid) return;
        string detected = HudLocalization.DetectGameLanguage();
        if (detected == _activeLang)
        {
            return;
        }
        _activeLang = detected;
        ApplyLocalizedStaticTexts();
    }

    private void ApplyLocalizedStaticTexts()
    {
        HudStrings s = HudLocalization.For(_activeLang);
        _headerPanel.TooltipText = s.HeaderDragTooltip;
        _titleLabel.Text = s.Title;
        _modeBadgePanel.TooltipText = s.ModeBadgeTooltip;
        _opacityBtn.TooltipText = s.OpacityTooltip;
        _collapseBtn.TooltipText = s.CollapseTooltip;

        for (int i = 0; i < 4; i++)
        {
            AiModMode m = (AiModMode)i;
            _modeButtons[i].Text = s.ModeShort(m);
            _modeButtons[i].TooltipText = s.ModeTooltip(m);
        }

        _stepBtn.Text = s.StepButton;
        _stepBtn.TooltipText = s.StepTooltip;
        _speedBtn.TooltipText = s.SpeedTooltip;
        _deltaBtn.TooltipText = s.DeltaThresholdTooltip;
        _compactBtn.Text = s.CompactButton(_prefs.Compact);
        _compactBtn.TooltipText = s.CompactTooltip;
        ApplyBadgesButtonStyles();

        _recHeadingLabel.Text = s.RecHeading;
        _recHintLabel.Text = s.RecHint;
        _footerLabel.Text = s.FooterHint;
        RefreshCompactBadgeText();
    }

    private void OnModeBadgeGuiInput(InputEvent @event)
    {
        if (@event is InputEventMouseButton { Pressed: true, ButtonIndex: MouseButton.Left or MouseButton.Right } mb)
        {
            int step = mb.ButtonIndex == MouseButton.Left ? 1 : 3;
            ModeSelected?.Invoke((AiModMode)(((int)_currentMode + step) % 4));
            _modeBadgePanel.AcceptEvent();
        }
    }

    private void OnSpeedButtonGuiInput(InputEvent @event)
    {
        if (@event is InputEventMouseButton mb
            && mb.ButtonIndex == MouseButton.Right
            && mb.Pressed)
        {
            SpeedStepRequested?.Invoke(-1);
            _speedBtn.AcceptEvent();
        }
    }

    private void OnHeaderGuiInput(InputEvent @event)
    {
        if (@event is InputEventMouseButton mb && mb.ButtonIndex == MouseButton.Left)
        {
            if (mb.Pressed)
            {
                if (mb.DoubleClick)
                {
                    _isDragging = false;
                    ResetPositionToDefault();
                    _headerPanel.AcceptEvent();
                    return;
                }

                _isDragging = true;
                _dragGrabOffset = mb.GlobalPosition - _panel.Position;
                UpdateDragVisuals();
                _headerPanel.AcceptEvent();
            }
            else if (_isDragging)
            {
                FinishDrag();
                _headerPanel.AcceptEvent();
            }
        }
        else if (@event is InputEventMouseMotion motion && _isDragging)
        {
            if ((motion.ButtonMask & MouseButtonMask.Left) == 0)
            {
                FinishDrag();
                return;
            }

            Vector2 target = motion.GlobalPosition - _dragGrabOffset;
            SetClampedPanelPosition(target.X, target.Y);
            _headerPanel.AcceptEvent();
        }
    }

    private void FinishDrag()
    {
        _isDragging = false;
        UpdateDragVisuals();
        _prefs.HasCustomPosition = true;
        _prefs.PosX = _panel.Position.X;
        _prefs.PosY = _panel.Position.Y;
        SavePreferences();
    }

    private void UpdateDragVisuals()
    {
        Color accent = HudTheme.GetModeAccent(_currentMode);
        _panel.AddThemeStyleboxOverride("panel", HudTheme.CreateMainPanelStyle(accent, _isDragging));
        _headerPanel.AddThemeStyleboxOverride("panel", HudTheme.CreateHeaderStyle(_isDragging, _prefs.Collapsed));
        ApplyPanelOpacity();
    }

    private void ResetPositionToDefault()
    {
        _prefs.HasCustomPosition = false;
        UpdateDragVisuals();
        ApplyInitialPosition();
        SavePreferences();
    }

    private void ApplyInitialPosition()
    {
        if (!IsValid) return;
        _panel.ResetSize();
        Vector2 viewport = GetViewportSize();
        Vector2 size = GetEffectivePanelSize();

        if (_prefs.HasCustomPosition)
        {
            (float cx, float cy) = HudGeometry.ClampPosition(
                _prefs.PosX, _prefs.PosY, viewport.X, viewport.Y, size.X, size.Y, margin: 8f);
            _panel.Position = new Vector2(cx, cy);
        }
        else
        {
            (float dx, float dy) = HudGeometry.ComputeDefaultPosition(
                viewport.X, viewport.Y, size.X, size.Y, ViewportMargin);
            _panel.Position = new Vector2(dx, dy);
        }
    }

    private void ResetAndClampLayout()
    {
        if (!IsValid) return;
        _panel.ResetSize();
        if (_prefs.HasCustomPosition)
        {
            SetClampedPanelPosition(_panel.Position.X, _panel.Position.Y);
        }
        else
        {
            ApplyInitialPosition();
        }
    }

    private void OnViewportSizeChanged()
    {
        if (!IsValid) return;
        Callable.From(ResetAndClampLayout).CallDeferred();
    }

    private void SetClampedPanelPosition(float x, float y)
    {
        Vector2 viewport = GetViewportSize();
        Vector2 size = GetEffectivePanelSize();
        (float cx, float cy) = HudGeometry.ClampPosition(x, y, viewport.X, viewport.Y, size.X, size.Y, margin: 8f);
        _panel.Position = new Vector2(cx, cy);
    }

    private Vector2 GetViewportSize()
    {
        Viewport? vp = _layer.GetViewport();
        if (vp != null)
        {
            Rect2 rect = vp.GetVisibleRect();
            if (rect.Size.X > 64f && rect.Size.Y > 64f)
            {
                return rect.Size;
            }
        }
        return new Vector2(1920f, 1080f);
    }

    private Vector2 GetEffectivePanelSize()
    {
        Vector2 min = _panel.GetCombinedMinimumSize();
        Vector2 cur = _panel.Size;
        float w = MathF.Max(cur.X, MathF.Max(min.X, PanelWidth));
        float h = MathF.Max(cur.Y, MathF.Max(min.Y, 40f));
        return new Vector2(w, h);
    }

    private void CycleOpacity()
    {
        _prefs.OpacityLevel = HudPreferences.NormalizeOpacityLevel(_prefs.OpacityLevel + 1);
        _opacityBtn.Text = HudPreferences.GetOpacityLabel(_prefs.OpacityLevel);
        _isPreviewingOpacity = true;
        ApplyPanelOpacity();
        SavePreferences();
    }

    private void ToggleBadges(bool winRate)
    {
        // Settles the win rate switch first, so that it stops following the probability one.
        _prefs.ShowWinRateBadges = ShowWinRateBadges;
        if (winRate)
        {
            _prefs.ShowWinRateBadges = !_prefs.ShowWinRateBadges;
        }
        else
        {
            _prefs.ShowFloatingBadges = !_prefs.ShowFloatingBadges;
        }
        ApplyBadgesButtonStyles();
        // Redrawn with the new content on the next evaluation.
        ClearBadges();
        SavePreferences();
    }

    private void ApplyBadgesButtonStyles()
    {
        HudStrings s = HudLocalization.For(_activeLang);
        _winBadgesBtn.TooltipText = s.WinBadgesTooltip;
        _winBadgesBtn.Text = s.WinBadgesButton(ShowWinRateBadges);
        HudTheme.ApplyToggleStyle(_winBadgesBtn, ShowWinRateBadges);
        _probBadgesBtn.TooltipText = s.ProbBadgesTooltip;
        _probBadgesBtn.Text = s.ProbBadgesButton(_prefs.ShowFloatingBadges);
        HudTheme.ApplyToggleStyle(_probBadgesBtn, _prefs.ShowFloatingBadges);
    }

    private float ShownWinDelta => _winDelta.PointsAtLeast(HudPreferences.GetDeltaThreshold(_prefs.DeltaThresholdIndex));

    private void StepDeltaThreshold(int step)
    {
        _prefs.DeltaThresholdIndex = HudPreferences.NormalizeDeltaThresholdIndex(_prefs.DeltaThresholdIndex + step);
        RefreshDeltaButtonText();
        _kpiWin.SetDelta(ShownWinDelta, _activeLang);
        RefreshCompactBadgeText();
        SavePreferences();
    }

    private void RefreshDeltaButtonText()
        => _deltaBtn.Text = $"Δ{HudPreferences.GetDeltaThreshold(_prefs.DeltaThresholdIndex):0.#}";

    private void OnDeltaButtonGuiInput(InputEvent @event)
    {
        if (@event is InputEventMouseButton { Pressed: true, ButtonIndex: MouseButton.Right })
        {
            StepDeltaThreshold(-1);
            _deltaBtn.AcceptEvent();
        }
    }

    private float TargetPanelAlpha => _isDragging || (_isPanelHovered && !_isPreviewingOpacity)
        ? 1.0f
        : HudPreferences.GetOpacityAlpha(_prefs.OpacityLevel);

    private void ApplyPanelOpacity()
    {
        if (!IsValid) return;
        _currentAlpha = TargetPanelAlpha;
        _panel.Modulate = new Color(1f, 1f, 1f, _currentAlpha);
    }

    private static HudPreferences LoadPreferences(ModStorage storage)
    {
        try
        {
            string? json = storage.Exists(SettingsFileName)
                ? storage.ReadText(SettingsFileName)
                : null;
            return HudPreferencesCodec.Deserialize(json);
        }
        catch
        {
            return new HudPreferences();
        }
    }

    private void SavePreferences()
    {
        try
        {
            _storage.WriteText(SettingsFileName, HudPreferencesCodec.Serialize(_prefs));
        }
        catch
        {
            // Ignore storage write errors so HUD remains responsive.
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
            badge.AddThemeStyleboxOverride("panel", _badgeStyleSecondary);

            // Probability over win rate change: side by side they are wider than a shop item.
            var lines = new VBoxContainer
            {
                MouseFilter = Control.MouseFilterEnum.Ignore
            };
            lines.AddThemeConstantOverride("separation", 0);
            var lbl = new Label
            {
                HorizontalAlignment = HorizontalAlignment.Center,
                MouseFilter = Control.MouseFilterEnum.Ignore
            };
            lbl.AddThemeFontSizeOverride("font_size", 12);
            var forecast = new Label
            {
                Visible = false,
                HorizontalAlignment = HorizontalAlignment.Center,
                MouseFilter = Control.MouseFilterEnum.Ignore
            };
            forecast.AddThemeFontSizeOverride("font_size", 12);
            lines.AddChild(lbl);
            lines.AddChild(forecast);
            badge.AddChild(lines);

            _badgeRoot.AddChild(badge);
            _badgePool.Add(badge);
            _badgeTiers.Add(-1);
        }
    }

    private static string FormatDelta(float points) => $"{points:+0.0;-0.0}%";

    /// <summary>Shows a predicted win rate change; hidden when there is none.</summary>
    private static void SetForecast(Label label, WinForecast? forecast, string language)
    {
        label.Visible = forecast != null;
        if (forecast is not { Points: float points, Kind: ForecastKind kind })
        {
            return;
        }

        string text = $"{points:+0.0;-0.0;0.0}%";
        label.Text = kind switch
        {
            ForecastKind.Best => HudLocalization.For(language).FormatForecastBest(text),
            ForecastKind.Expected => HudLocalization.For(language).FormatForecastExpected(text),
            ForecastKind.Baseline => HudLocalization.For(language).ForecastBaseline,
            ForecastKind.Discard => HudLocalization.For(language).FormatForecastDiscard(text),
            _ => text,
        };
        // Re-applying an unchanged theme color would re-shape the text every tick.
        Color color = MathF.Abs(points) < 0.05f ? HudTheme.TextMuted : HudTheme.GetChangeColor(points, language);
        if (!label.HasThemeColorOverride("font_color") || label.GetThemeColor("font_color") != color)
        {
            label.AddThemeColorOverride("font_color", color);
        }
    }

    private sealed class KpiCardView
    {
        public PanelContainer Root { get; }
        private readonly Label _captionLabel;
        private readonly Label _deltaLabel;
        private readonly Label _valueLabel;
        private Color? _valueColor;
        private Color? _deltaColor;

        public KpiCardView(string caption)
        {
            Root = new PanelContainer
            {
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill
            };
            Root.AddThemeStyleboxOverride("panel", HudTheme.CreateInfoStyle(radius: 7, padX: 6, padY: 5));

            var box = new VBoxContainer();
            box.AddThemeConstantOverride("separation", 1);

            _captionLabel = new Label
            {
                Text = caption,
                HorizontalAlignment = HorizontalAlignment.Center
            };
            _captionLabel.AddThemeFontSizeOverride("font_size", 9);
            _captionLabel.AddThemeColorOverride("font_color", HudTheme.TextMuted);

            _valueLabel = new Label
            {
                Text = "-",
                HorizontalAlignment = HorizontalAlignment.Center
            };
            _valueLabel.AddThemeFontSizeOverride("font_size", 12);
            _valueLabel.AddThemeColorOverride("font_color", HudTheme.TextPrimary);

            _deltaLabel = new Label
            {
                Visible = false
            };
            _deltaLabel.AddThemeFontSizeOverride("font_size", 9);

            var captionRow = new HBoxContainer
            {
                Alignment = BoxContainer.AlignmentMode.Center
            };
            captionRow.AddThemeConstantOverride("separation", 3);
            captionRow.AddChild(_captionLabel);
            captionRow.AddChild(_deltaLabel);

            box.AddChild(captionRow);
            box.AddChild(_valueLabel);
            Root.AddChild(box);
        }

        public void SetDelta(float points, string language)
        {
            _deltaLabel.Visible = float.IsFinite(points);
            if (!_deltaLabel.Visible)
            {
                return;
            }

            _deltaLabel.Text = FormatDelta(points);
            Color color = HudTheme.GetChangeColor(points, language);
            if (_deltaColor != color)
            {
                _deltaColor = color;
                _deltaLabel.AddThemeColorOverride("font_color", color);
            }
        }

        public void SetCaption(string caption)
        {
            _captionLabel.Text = caption;
        }

        public void SetValue(string text, Color color)
        {
            _valueLabel.Text = text;
            if (_valueColor != color)
            {
                _valueColor = color;
                _valueLabel.AddThemeColorOverride("font_color", color);
            }
        }
    }

    private sealed class ActionRowView
    {
        public PanelContainer Root { get; }
        private readonly Label _rankLabel;
        private readonly Label _nameLabel;
        private readonly Label _probLabel;
        private readonly Label _forecastLabel;
        private readonly ProgressBar _bar;
        private readonly Action<int> _onClick;

        private int _actionId = -1;
        private bool _isTop;
        private bool _isHovered;
        private bool _interactive = true;

        public ActionRowView(int rank, Action<int> onClick)
        {
            _onClick = onClick;

            Root = new PanelContainer
            {
                Visible = false,
                MouseFilter = Control.MouseFilterEnum.Stop,
                MouseDefaultCursorShape = Control.CursorShape.PointingHand
            };
            Root.GuiInput += OnGuiInput;
            Root.MouseEntered += () =>
            {
                if (!_interactive) return;
                _isHovered = true;
                HudTheme.ApplyActionRowStyle(Root, _isTop, isHovered: true);
            };
            Root.MouseExited += () =>
            {
                _isHovered = false;
                HudTheme.ApplyActionRowStyle(Root, _isTop, isHovered: false);
            };

            var col = new VBoxContainer
            {
                MouseFilter = Control.MouseFilterEnum.Ignore
            };
            col.AddThemeConstantOverride("separation", 4);

            var topLine = new HBoxContainer
            {
                MouseFilter = Control.MouseFilterEnum.Ignore
            };
            topLine.AddThemeConstantOverride("separation", 6);

            _rankLabel = new Label
            {
                Text = $"#{rank}",
                CustomMinimumSize = new Vector2(20, 0),
                MouseFilter = Control.MouseFilterEnum.Ignore
            };
            _rankLabel.AddThemeFontSizeOverride("font_size", 11);

            _nameLabel = new Label
            {
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
                ClipText = true,
                TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
                MouseFilter = Control.MouseFilterEnum.Ignore
            };
            _nameLabel.AddThemeFontSizeOverride("font_size", 12);

            _probLabel = new Label
            {
                HorizontalAlignment = HorizontalAlignment.Right,
                CustomMinimumSize = new Vector2(44, 0),
                MouseFilter = Control.MouseFilterEnum.Ignore
            };
            _probLabel.AddThemeFontSizeOverride("font_size", 12);

            _forecastLabel = new Label
            {
                Visible = false,
                MouseFilter = Control.MouseFilterEnum.Ignore
            };
            _forecastLabel.AddThemeFontSizeOverride("font_size", 11);

            topLine.AddChild(_rankLabel);
            topLine.AddChild(_nameLabel);
            topLine.AddChild(_forecastLabel);
            topLine.AddChild(_probLabel);

            _bar = new ProgressBar
            {
                MinValue = 0,
                MaxValue = 100,
                Value = 0,
                ShowPercentage = false,
                CustomMinimumSize = new Vector2(0, 4),
                MouseFilter = Control.MouseFilterEnum.Ignore
            };

            col.AddChild(topLine);
            col.AddChild(_bar);
            Root.AddChild(col);
        }

        public void Bind(int actionId, string label, float probability, bool isTop, HudStrings strings,
            WinForecast? forecast, string language)
        {
            _actionId = actionId;
            _interactive = true;
            Root.MouseDefaultCursorShape = Control.CursorShape.PointingHand;
            Root.Modulate = Colors.White;
            // A row going interactive again under a resting cursor gets no MouseEntered, so look.
            bool hovered = Root.IsVisibleInTree() && Root.GetGlobalRect().HasPoint(Root.GetGlobalMousePosition());
            bool styleDirty = !Root.Visible || _isTop != isTop || _isHovered != hovered;
            _isTop = isTop;
            _isHovered = hovered;

            float pct = Math.Clamp(probability * 100f, 0f, 100f);
            _nameLabel.Text = label;
            _probLabel.Text = $"{pct:0.0}%";
            _bar.Value = pct;
            Root.TooltipText = strings.RecRowTooltip(label, pct);
            SetForecast(_forecastLabel, forecast, language);
            if (_forecastLabel.Visible)
            {
                Root.TooltipText += "\n" + strings.ForecastTooltip;
            }

            if (styleDirty)
            {
                HudTheme.ApplyActionRowStyle(Root, _isTop, _isHovered);
                HudTheme.ApplyProgressBarStyle(_bar, _isTop);
                _rankLabel.AddThemeColorOverride("font_color", _isTop ? HudTheme.GoldAccent : HudTheme.TextMuted);
                _nameLabel.AddThemeColorOverride("font_color", _isTop ? HudTheme.TextPrimary : new Color(0.88f, 0.91f, 0.96f));
                _probLabel.AddThemeColorOverride("font_color", _isTop ? HudTheme.GoldAccent : HudTheme.AccentAdvisor);
            }

            Root.Visible = true;
        }

        public void SetInteractive(bool enabled)
        {
            _interactive = enabled;
            Root.MouseDefaultCursorShape = enabled ? Control.CursorShape.PointingHand : Control.CursorShape.Arrow;
            Root.Modulate = enabled ? Colors.White : new Color(1f, 1f, 1f, 0.58f);
            if (!enabled && _isHovered)
            {
                _isHovered = false;
                HudTheme.ApplyActionRowStyle(Root, _isTop, isHovered: false);
            }
        }

        public void HideRow()
        {
            _actionId = -1;
            _isHovered = false;
            _interactive = false;
            Root.Visible = false;
        }

        private void OnGuiInput(InputEvent @event)
        {
            if (_interactive
                && @event is InputEventMouseButton mb
                && mb.ButtonIndex == MouseButton.Left
                && mb.Pressed
                && _actionId >= 0)
            {
                _onClick(_actionId);
                Root.AcceptEvent();
            }
        }
    }
}
