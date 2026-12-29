using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.Combat;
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
using Sts2Rl.SpireObs.Ui;

namespace Sts2AiAutoPlay;

/// <summary>
/// Draggable Godot CanvasLayer HUD supporting two live-switchable visual themes
/// (Slay the Spire 2 native game-art style and the original dark glassmorphic UI):
/// 1) Draggable header with viewport clamping, double-click reset, style/opacity/compact/collapse controls &amp; persistence,
/// 2) Direct segmented mode switcher (OFF / ADV / CMBT / FULL) &amp; quick toolbar (Step / Speed / Tags),
/// 3) Structured KPI telemetry cards (Win %, Value, Est.HP, +Floors) &amp; dynamic Guard/Alert banner,
/// 4) Clickable Top-5 recommended action rows with probability fill bars,
/// 5) Tiered floating probability badges projected onto on-screen cards/buttons/map nodes.
/// Compact mode reduces the body to the recommendation rows, only the top one by default (plus status and alert banners).
/// </summary>
public sealed class AiModOverlay
{
    private const float ExpandedWidth = 368f;
    private const float NarrowWidth = 248f;
    // Wider than the collapsed bar so the compact title bar fits mode, win rate and three buttons without resizing.
    private const float CompactWidth = 288f;
    private const float ViewportMargin = 14f;
    private const int MaxRecommendations = HudPreferences.MaxRecommendationCount;
    private const float ResizeGripHeight = 8f;
    private const float RecommendationSpacing = 4f;
    private const int FooterFontSize = 10;
    private const int MinFooterFontSize = 8;

    private readonly CanvasLayer _layer;
    private readonly Control _badgeRoot;
    private readonly PanelContainer _panel;
    private readonly PanelContainer _headerPanel;
    private readonly HBoxContainer _headerRow;
    private readonly Control _headerEarOverlay;
    private readonly Label _gripLabel;
    private readonly CenterContainer _dotCenter;
    private readonly Panel _statusDot;
    private readonly Label _titleLabel;
    private readonly PanelContainer _modeBadgePanel;
    private readonly Label _modeBadgeLabel;
    private readonly Button _settingsBtn;
    private readonly Button _styleBtn;
    private readonly Button _opacityBtn;
    private readonly Button _compactBtn;
    private readonly Button _collapseBtn;

    private readonly PanelContainer _bodyWell;
    private readonly TextureRect _bodyWellBg;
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
    private readonly VBoxContainer _extensionBox;
    private readonly Dictionary<string, (IHostHudExtension Extension, Control Control)> _mountedExtensions = new(StringComparer.Ordinal);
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
    private StyleBox _badgeStylePreview;
    private bool _preview;
    // Look last applied to each pooled badge (-1 = none): theme overrides re-shape text even when unchanged.
    private readonly List<int> _badgeTiers = new();
    private readonly List<Vector2> _badgeSizes = new();
    private StyleBox _badgeStyleTop;
    private StyleBox _badgeStyleSecondary;
    private StyleBox _badgeStyleLow;

    private ulong _lastLangPollMs;
    private ulong _lastPanelShrinkCheckMs;
    private ulong _lastAnchorCollectMs;
    private Rect2 _lastHandlePanelRect;
    private bool _lastHandleResizable;
    private bool _handleStateValid;

    private SpireNetPrediction? _lastRecPred;
    private ulong _lastRecStateKey;
    private DecisionKind _lastRecKind;
    private int _lastRecActionCount;
    private int _lastRecFloor;
    private string _lastRecBanner = string.Empty;
    private bool _lastRecBannerIsError;
    private bool _lastRecPreview;
    private bool _lastRecPreviewAllowsStep;
    private IReadOnlyDictionary<int, WinForecast>? _lastRecForecast;
    private bool _lastRecShowBadges;
    private bool _lastRecShowWinBadges;
    private HudStyle _lastRecStyle;
    private string _lastRecLang = string.Empty;
    private int _lastRecCount;
    private bool _lastRecCollapsed;
    private bool _lastRecCompact;
    private string _lastRecModelTag = string.Empty;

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
    private readonly Control _resizeTopHandle;
    private readonly Control _resizeBottomHandle;
    // -1 while dragging the top edge, 1 the bottom edge, 0 when not resizing.
    private int _resizeEdge;
    private float _resizeStartY;
    private float _resizeStartTop;
    private float _resizeStartBottom;
    private float _resizeRowStep;
    private int _resizeStartShown;
    private int _resizeStartCount;
    private (string, float, HudStyle) _footerFit;

    private AiModMode _currentMode = (AiModMode)(-1);
    private float _currentDelaySec = -1f;
    private bool _headerInitialized;
    private string _lastIdleStatus = string.Empty;
    private bool _lastIdleIsError;
    private float _lastWinPct = float.NaN;
    private float _lastPredValue = float.NaN;
    private float _lastHpRatio = float.NaN;
    private bool _lastShowingFloor;
    private readonly WinRateDelta _winDelta = new();

    internal HudStyle ActiveStyle => _prefs.Style ?? HudStyle.Spire;

    internal static HudStyle ReadSavedStyle(ModStorage storage)
        => LoadPreferences(storage).Style ?? HudStyle.Spire;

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

        _badgeStyleTop = HudTheme.CreateFloatingBadgeStyle(ActiveStyle, isTop: true, probability: 1f);
        _badgeStyleSecondary = HudTheme.CreateFloatingBadgeStyle(ActiveStyle, isTop: false, probability: 0.25f);
        _badgeStyleLow = HudTheme.CreateFloatingBadgeStyle(ActiveStyle, isTop: false, probability: 0.03f);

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
        _badgeStylePreview = HudTheme.CreatePreviewBadgeStyle(ActiveStyle);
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

        _headerRow = new HBoxContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        _headerRow.AddThemeConstantOverride("separation", 5);
        _headerRow.SortChildren += ApplyHeaderRibbonCurve;

        _gripLabel = new Label
        {
            Text = "::",
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            VerticalAlignment = VerticalAlignment.Center
        };
        _gripLabel.AddThemeFontSizeOverride("font_size", 12);
        _headerRow.AddChild(_gripLabel);

        _dotCenter = new CenterContainer
        {
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        _statusDot = new Panel
        {
            CustomMinimumSize = new Vector2(9, 9),
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        _dotCenter.AddChild(_statusDot);
        _headerRow.AddChild(_dotCenter);

        _titleLabel = new Label
        {
            Text = s.Title,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            VerticalAlignment = VerticalAlignment.Center
        };
        _titleLabel.AddThemeFontSizeOverride("font_size", 13);
        _headerRow.AddChild(_titleLabel);

        _modeBadgePanel = new PanelContainer
        {
            MouseFilter = Control.MouseFilterEnum.Stop,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
            SizeFlagsHorizontal = Control.SizeFlags.ShrinkBegin,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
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
        _headerRow.AddChild(_modeBadgePanel);

        var headerSpacer = new Control
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        _headerRow.AddChild(headerSpacer);

        _settingsBtn = new Button
        {
            Text = s.SettingsButton,
            CustomMinimumSize = new Vector2(36, 22),
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            TooltipText = s.SettingsTooltip
        };
        _settingsBtn.Pressed += ToggleSettingsPanel;
        _headerRow.AddChild(_settingsBtn);

        _styleBtn = new Button
        {
            Text = s.StyleButton(ActiveStyle),
            CustomMinimumSize = new Vector2(40, 22),
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            TooltipText = s.StyleTooltip
        };
        _styleBtn.Pressed += ToggleStyle;
        _headerRow.AddChild(_styleBtn);

        _opacityBtn = new Button
        {
            Text = HudPreferences.GetOpacityLabel(_prefs.OpacityLevel),
            CustomMinimumSize = new Vector2(40, 22),
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            TooltipText = s.OpacityTooltip
        };
        _opacityBtn.Pressed += CycleOpacity;
        _headerRow.AddChild(_opacityBtn);

        _compactBtn = new Button
        {
            Text = s.CompactButton(_prefs.Compact),
            CustomMinimumSize = new Vector2(40, 22),
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            TooltipText = s.CompactTooltip
        };
        _compactBtn.Pressed += ToggleCompact;
        _headerRow.AddChild(_compactBtn);

        _collapseBtn = new Button
        {
            Text = _prefs.Collapsed ? "+" : "-",
            CustomMinimumSize = new Vector2(24, 22),
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            TooltipText = s.CollapseTooltip
        };
        _collapseBtn.Pressed += ToggleCollapse;
        _headerRow.AddChild(_collapseBtn);

        // Non-clipping overlay sharing _headerRow's origin so Spire mode can pin _collapseBtn onto the right ribbon ear.
        _headerEarOverlay = new Control
        {
            MouseFilter = Control.MouseFilterEnum.Ignore
        };

        _headerPanel.AddChild(_headerRow);
        _headerPanel.AddChild(_headerEarOverlay);
        rootBox.AddChild(_headerPanel);

        // 2. Main Body Container (wrapped in _bodyWell so Spire style layers darkened flipped reward_panel.png
        //    inside the bright outer reward_panel.png frame, mirroring RewardsScreen's RewardContainerMask).
        _bodyWell = new PanelContainer
        {
            Visible = !_prefs.Collapsed
        };
        _bodyWellBg = new TextureRect
        {
            ExpandMode = TextureRect.ExpandModeEnum.IgnoreSize,
            StretchMode = TextureRect.StretchModeEnum.Scale,
            FlipH = true,
            FlipV = true,
            SelfModulate = new Color(0.31f, 0.31f, 0.31f, 0.96f),
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Visible = false
        };
        _bodyWell.AddChild(_bodyWellBg);

        _bodyMargin = new MarginContainer();

        var bodyBox = new VBoxContainer();
        bodyBox.AddThemeConstantOverride("separation", 8);

        // 2a. Segmented Mode Switcher.
        _modeSwitcherPanel = new PanelContainer();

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
        _stepBtn.Pressed += () => StepOnceRequested?.Invoke();
        _toolRow.AddChild(_stepBtn);

        _speedBtn = new Button
        {
            Text = $"{HudPreferences.GetDelaySeconds(_prefs.DelayPresetIndex):0.00}s",
            CustomMinimumSize = new Vector2(56, 0),
            TooltipText = s.SpeedTooltip
        };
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
        _idleStatusLabel = new Label
        {
            Text = s.StatusWaiting,
            AutowrapMode = TextServer.AutowrapMode.WordSmart
        };
        _idleStatusLabel.AddThemeFontSizeOverride("font_size", 12);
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
        _activeSection.AddChild(_metaLabel);

        _recHeaderRow = new HBoxContainer();
        _recHeadingLabel = new Label
        {
            Text = s.RecHeading,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill
        };
        _recHeadingLabel.AddThemeFontSizeOverride("font_size", 10);
        _recHintLabel = new Label
        {
            Text = s.RecHint
        };
        _recHintLabel.AddThemeFontSizeOverride("font_size", 10);
        _recHeaderRow.AddChild(_recHeadingLabel);
        _recHeaderRow.AddChild(_recHintLabel);
        _activeSection.AddChild(_recHeaderRow);

        var recListBox = new VBoxContainer();
        recListBox.AddThemeConstantOverride("separation", (int)RecommendationSpacing);
        _extraRowsBox = new VBoxContainer();
        _extraRowsBox.AddThemeConstantOverride("separation", (int)RecommendationSpacing);
        for (int i = 0; i < MaxRecommendations; i++)
        {
            var row = new ActionRowView(i + 1, actionId => ActionSelected?.Invoke(actionId), QuickBanFromRow);
            _actionRows[i] = row;
            (i == 0 ? recListBox : _extraRowsBox).AddChild(row.Root);
        }
        recListBox.AddChild(_extraRowsBox);
        _activeSection.AddChild(recListBox);
        bodyBox.AddChild(_activeSection);
        // Below the recommendations, so that a banner coming and going never moves the row to click.
        bodyBox.AddChild(_alertBannerPanel);

        // 2e-bis. Extension slot for add-on mods (e.g. Sts2AiTeammate); stays hidden when no extension is visible
        // so bodyBox does not insert a trailing separation gap below the recommendation row in Compact mode.
        _extensionBox = new VBoxContainer { Visible = false };
        _extensionBox.AddThemeConstantOverride("separation", 6);
        bodyBox.AddChild(_extensionBox);

        // 2f. Subtle hotkey footer.
        _footerLabel = new Label
        {
            Text = s.FooterHint,
            HorizontalAlignment = HorizontalAlignment.Center,
            ClipText = true,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis
        };
        _footerLabel.AddThemeFontSizeOverride("font_size", FooterFontSize);
        bodyBox.AddChild(_footerLabel);

        _bodyMargin.AddChild(bodyBox);
        _bodyWell.AddChild(_bodyMargin);
        rootBox.AddChild(_bodyWell);
        _panel.AddChild(rootBox);
        _layer.AddChild(_panel);
        // Added after the panel so that they take the mouse first at its edges.
        _resizeTopHandle = CreateResizeHandle(edge: -1, s);
        _resizeBottomHandle = CreateResizeHandle(edge: 1, s);
        parent.AddChild(_layer);

        ApplyLayoutMode();
        ApplyPanelOpacity();
        UpdateHeader(AiModMode.Advisor, 0.45f, s.StatusWaiting);
        SyncExtensions();
        HudExtensionRegistry.Changed += OnExtensionsChanged;
        _layer.TreeExiting += () =>
        {
            HudExtensionRegistry.Changed -= OnExtensionsChanged;
            _mountedExtensions.Clear();
        };
        ApplyStyle();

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
    public bool NeedsWinForecasts => IsValid && ((!_prefs.Collapsed && !_prefs.Compact) || ShowWinRateBadges);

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
            if (_resizeEdge != 0)
            {
                FinishResize();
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

        ulong nowMs = Time.GetTicksMsec();
        if (nowMs - _lastLangPollMs >= 500)
        {
            _lastLangPollMs = nowMs;
            SyncLanguageIfNeeded();
        }

        if (_isDragging && !Input.IsMouseButtonPressed(MouseButton.Left))
        {
            FinishDrag();
        }
        if (_resizeEdge != 0 && !Input.IsMouseButtonPressed(MouseButton.Left))
        {
            FinishResize();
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
        // first be measured far too tall. Check periodically rather than traversing min-sizes/children every frame.
        if (_resizeEdge != 0 || nowMs - _lastPanelShrinkCheckMs >= 120)
        {
            _lastPanelShrinkCheckMs = nowMs;
            SyncExtensionBoxVisibility();
            Vector2 excess = _panel.Size - _panel.GetCombinedMinimumSize();
            if (excess.X > 0.5f || excess.Y > 0.5f)
            {
                _panel.ResetSize();
            }
        }
        if (_resizeEdge < 0)
        {
            // The bottom edge stays put while the top one is dragged.
            _panel.Position = new Vector2(_panel.Position.X, MathF.Max(8f, _resizeStartBottom - _panel.Size.Y));
        }
        PlaceResizeHandles();
        FitFooterFont();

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
        _lastRecPred = null;
        // Choosing a Mend target reads as a transition, so the held item's targets stay.
        _screenAnchors.Clear();
        RenderBadges();
        if (_preview)
        {
            _preview = false;
            if (_bannerStyleIsError != true)
            {
                _alertBannerPanel.Visible = false;
            }
        }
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
        ApplyModeVisuals(_headerInitialized ? _currentMode : AiModMode.Advisor);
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

    private void ToggleStyle()
    {
        if (!IsValid) return;
        _prefs.Style = ActiveStyle == HudStyle.Spire ? HudStyle.Classic : HudStyle.Spire;
        ApplyLayoutMode();
        ApplyStyle();
        SavePreferences();
        Callable.From(ResetAndClampLayout).CallDeferred();
    }

    private void ApplyStyle()
    {
        HudStyle style = ActiveStyle;
        bool spire = style == HudStyle.Spire;
        HudStrings s = HudLocalization.For(_activeLang);

        Theme? theme = HudTheme.GetPanelTheme(style, _activeLang);
        _panel.Theme = theme;
        _badgeRoot.Theme = theme;
        _resizeTopHandle.Theme = theme;
        _resizeBottomHandle.Theme = theme;

        _bodyWell.AddThemeStyleboxOverride("panel", HudTheme.CreateBodyWellStyle(style));
        Texture2D? rewardPanelTex = spire ? HudTheme.GetRewardPanelTexture() : null;
        _bodyWellBg.Texture = rewardPanelTex;
        _bodyWellBg.Visible = spire && rewardPanelTex != null;

        (int mLeft, int mRight, int mTop, int mBottom) = HudTheme.GetBodyMargins(style);
        _bodyMargin.AddThemeConstantOverride("margin_left", mLeft);
        _bodyMargin.AddThemeConstantOverride("margin_right", mRight);
        _bodyMargin.AddThemeConstantOverride("margin_top", mTop);

        foreach (IHostHudExtension ext in HudExtensionRegistry.Snapshot())
        {
            NotifyExtensionThemeSafe(ext, style, _activeLang);
        }
        _bodyMargin.AddThemeConstantOverride("margin_bottom", mBottom);

        _gripLabel.Text = "::";
        _gripLabel.AddThemeColorOverride("font_color", HudTheme.GetGripColor(style));
        HudTheme.ApplyLabelEmphasis(_gripLabel, style, _activeLang, bold: false);

        _titleLabel.AddThemeFontSizeOverride("font_size", 13);
        _titleLabel.AddThemeColorOverride("font_color", HudTheme.GetHeaderTitleColor(style));
        HudTheme.ApplyLabelEmphasis(_titleLabel, style, _activeLang, bold: true, outlineSize: 3, bannerTone: true);

        _modeBadgeLabel.AddThemeFontSizeOverride("font_size", spire ? 12 : 11);
        HudTheme.ApplyLabelEmphasis(_modeBadgeLabel, style, _activeLang, bold: true, outlineSize: spire ? 3 : 0, bannerTone: spire);

        int headerBtnSize = spire ? 11 : 10;
        _settingsBtn.Text = s.SettingsButton;
        _settingsBtn.TooltipText = s.SettingsTooltip;
        HudTheme.ApplyHeaderButtonStyle(_settingsBtn, style, fontSize: headerBtnSize, padX: 5, padY: 2);
        _styleBtn.Text = s.StyleButton(style);
        _styleBtn.TooltipText = s.StyleTooltip;
        HudTheme.ApplyHeaderButtonStyle(_styleBtn, style, fontSize: headerBtnSize, padX: 5, padY: 2);
        HudTheme.ApplyHeaderButtonStyle(_opacityBtn, style, fontSize: headerBtnSize, padX: 5, padY: 2);
        HudTheme.ApplyHeaderButtonStyle(_compactBtn, style, fontSize: headerBtnSize, padX: 5, padY: 2);
        SettingsOverlayPanel.NotifyThemeChanged(style, _activeLang);
        HudTheme.ApplyCollapseButtonStyle(_collapseBtn, style);
        bool pinToEar = spire && HudTheme.HasRewardBannerTexture;
        Node desiredCollapseParent = pinToEar ? _headerEarOverlay : _headerRow;
        if (_collapseBtn.GetParent() != desiredCollapseParent)
        {
            _collapseBtn.GetParent()?.RemoveChild(_collapseBtn);
            desiredCollapseParent.AddChild(_collapseBtn);
        }
        _collapseBtn.CustomMinimumSize = pinToEar ? new Vector2(20, 20) : new Vector2(24, 22);
        _headerPanel.CustomMinimumSize = spire
            ? new Vector2(0, HudTheme.GetRibbonBannerMetrics(_prefs.Collapsed).MinHeight)
            : Vector2.Zero;
        Callable.From(ApplyHeaderRibbonCurve).CallDeferred();

        _modeSwitcherPanel.AddThemeStyleboxOverride("panel", HudTheme.CreateModeSwitcherStyle(style));

        AiModMode modeForPaint = _headerInitialized ? _currentMode : AiModMode.Advisor;
        ApplyModeVisuals(modeForPaint);

        HudTheme.ApplyStepButtonStyle(_stepBtn, style);
        HudTheme.ApplyToolbarButtonStyle(_speedBtn, style);
        HudTheme.ApplyToolbarButtonStyle(_deltaBtn, style);
        ApplyBadgesButtonStyles();

        _idleCard.AddThemeStyleboxOverride("panel", HudTheme.CreateInfoStyle(style, radius: 8, padX: 10, padY: 8));
        _idleStatusLabel.AddThemeColorOverride("font_color",
            _lastIdleIsError ? HudTheme.GetDangerColor(style) : HudTheme.GetTextSecondary(style));

        if (_bannerStyleIsError is bool bannerErr)
        {
            bool wasBannerVisible = _alertBannerPanel.Visible;
            _bannerStyleIsError = null;
            if (wasBannerVisible)
            {
                ShowBanner(_alertBannerLabel.Text, bannerErr);
            }
        }

        _kpiWin.ApplyStyle(style, _activeLang);
        _kpiValue.ApplyStyle(style, _activeLang);
        _kpiHp.ApplyStyle(style, _activeLang);
        _kpiFloors.ApplyStyle(style, _activeLang);
        RefreshKpiColors();

        _metaLabel.AddThemeColorOverride("font_color", HudTheme.GetTextMuted(style));
        _recHeadingLabel.AddThemeColorOverride("font_color", HudTheme.GetRecHeadingColor(style));
        HudTheme.ApplyLabelEmphasis(_recHeadingLabel, style, _activeLang, bold: true);
        _recHintLabel.AddThemeColorOverride("font_color", HudTheme.GetRecHintColor(style));
        _footerLabel.AddThemeColorOverride("font_color", HudTheme.GetFooterColor(style));

        for (int i = 0; i < MaxRecommendations; i++)
        {
            _actionRows[i].ApplyStyle(style, _activeLang);
        }

        _badgeStyleTop = HudTheme.CreateFloatingBadgeStyle(style, isTop: true, probability: 1f);
        _badgeStyleSecondary = HudTheme.CreateFloatingBadgeStyle(style, isTop: false, probability: 0.25f);
        _badgeStyleLow = HudTheme.CreateFloatingBadgeStyle(style, isTop: false, probability: 0.03f);
        _badgeStylePreview = HudTheme.CreatePreviewBadgeStyle(style);
        for (int i = 0; i < _badgePool.Count; i++)
        {
            _badgeTiers[i] = -1;
            ApplyBadgeLabelEmphasis(_badgePool[i]);
        }
        if (_badgeAnchors.Count > 0 || _screenAnchors.Count > 0)
        {
            RenderBadges();
        }
    }

    private void ApplyModeVisuals(AiModMode mode)
    {
        HudStyle style = ActiveStyle;
        Color accent = HudTheme.GetModeAccent(mode, style);
        _statusDot.AddThemeStyleboxOverride("panel", HudTheme.CreateStatusDotStyle(style, accent));
        _modeBadgePanel.AddThemeStyleboxOverride("panel", HudTheme.CreatePillStyle(style, accent));
        _modeBadgeLabel.AddThemeColorOverride("font_color",
            style == HudStyle.Spire ? HudTheme.GetTextPrimary(style) : accent.Lightened(0.28f));
        _panel.AddThemeStyleboxOverride("panel", HudTheme.CreateMainPanelStyle(style, accent, _isDragging, _prefs.Collapsed));
        _headerPanel.AddThemeStyleboxOverride("panel", HudTheme.CreateHeaderStyle(style, _isDragging, _prefs.Collapsed));

        for (int i = 0; i < 4; i++)
        {
            HudTheme.ApplySegmentedModeStyle(_modeButtons[i], (AiModMode)i, (AiModMode)i == mode, style);
        }
    }

    private void RefreshKpiColors()
    {
        HudStyle style = ActiveStyle;
        Color primary = HudTheme.GetTextPrimary(style);
        if (float.IsFinite(_lastPredValue))
        {
            _kpiValue.SetValueColor(HudTheme.GetValueColor(_lastPredValue, _activeLang, style));
        }
        else
        {
            _kpiValue.SetValueColor(primary);
        }

        if (float.IsFinite(_lastWinPct))
        {
            _kpiWin.SetValueColor(HudTheme.GetWinRateColor(_lastWinPct, _activeLang, style));
            _kpiWin.SetDelta(ShownWinDelta, _activeLang, style);
            _kpiFloors.SetValueColor(HudTheme.GetAdvisorColor(style));
        }
        else
        {
            _kpiWin.SetValueColor(primary);
            _kpiFloors.SetValueColor(primary);
        }

        if (float.IsFinite(_lastHpRatio))
        {
            _kpiHp.SetValueColor(HudTheme.GetWinRateColor(_lastHpRatio, _activeLang, style));
        }
        else if (_lastShowingFloor)
        {
            _kpiHp.SetValueColor(HudTheme.GetGoldAccent(style));
        }
        else
        {
            _kpiHp.SetValueColor(primary);
        }
    }

    private void OnExtensionsChanged()
    {
        if (!IsValid)
        {
            return;
        }
        Callable.From(SyncExtensions).CallDeferred();
    }

    private static void NotifyExtensionThemeSafe(IHostHudExtension ext, HudStyle style, string language)
    {
        try
        {
            ext.OnHostThemeChanged(style, language);
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2AiAutoPlay] Extension '{ext.Id}' OnHostThemeChanged failed: {ex.Message}");
        }
    }

    private static void NotifyExtensionCompactSafe(IHostHudExtension ext, bool compact)
    {
        try
        {
            ext.OnHostCompactChanged(compact);
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2AiAutoPlay] Extension '{ext.Id}' OnHostCompactChanged failed: {ex.Message}");
        }
    }

    private void SyncExtensions()
    {
        if (!IsValid || !GodotObject.IsInstanceValid(_extensionBox))
        {
            return;
        }
        IHostHudExtension[] current = HudExtensionRegistry.Snapshot();
        var liveIds = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < current.Length; i++)
        {
            IHostHudExtension ext = current[i];
            liveIds.Add(ext.Id);
            if (_mountedExtensions.TryGetValue(ext.Id, out (IHostHudExtension Extension, Control Control) mounted)
                && GodotObject.IsInstanceValid(mounted.Control))
            {
                if (ReferenceEquals(mounted.Extension, ext))
                {
                    NotifyExtensionThemeSafe(ext, ActiveStyle, _activeLang);
                    NotifyExtensionCompactSafe(ext, _prefs.Compact);
                    continue;
                }
                // Extension instance was hot-replaced under the same Id: tear down the old control cleanly.
                mounted.Control.QueueFree();
                _mountedExtensions.Remove(ext.Id);
            }
            Control? ctrl;
            try
            {
                ctrl = ext.BuildControl();
            }
            catch (Exception ex)
            {
                GD.PrintErr($"[Sts2AiAutoPlay] Extension '{ext.Id}' BuildControl failed: {ex.Message}");
                continue;
            }
            if (ctrl == null)
            {
                continue;
            }
            _mountedExtensions[ext.Id] = (ext, ctrl);
            _extensionBox.AddChild(ctrl);
            NotifyExtensionThemeSafe(ext, ActiveStyle, _activeLang);
            NotifyExtensionCompactSafe(ext, _prefs.Compact);
        }

        var stale = new List<string>();
        foreach (KeyValuePair<string, (IHostHudExtension Extension, Control Control)> kv in _mountedExtensions)
        {
            if (!liveIds.Contains(kv.Key))
            {
                if (GodotObject.IsInstanceValid(kv.Value.Control))
                {
                    kv.Value.Control.QueueFree();
                }
                stale.Add(kv.Key);
            }
        }
        for (int i = 0; i < stale.Count; i++)
        {
            _mountedExtensions.Remove(stale[i]);
        }
        SyncExtensionBoxVisibility();
    }

    private void SyncExtensionBoxVisibility()
    {
        if (!GodotObject.IsInstanceValid(_extensionBox))
        {
            return;
        }
        bool anyVisible = false;
        int count = _extensionBox.GetChildCount();
        for (int i = 0; i < count; i++)
        {
            if (_extensionBox.GetChild(i) is CanvasItem ci && GodotObject.IsInstanceValid(ci) && ci.Visible)
            {
                anyVisible = true;
                break;
            }
        }
        if (_extensionBox.Visible != anyVisible)
        {
            _extensionBox.Visible = anyVisible;
        }
    }

    private void ApplyHeaderRibbonCurve()
    {
        if (!IsValid) return;

        ReadOnlySpan<Control> rowItems =
        [
            _dotCenter,
            _modeBadgePanel,
            _settingsBtn,
            _styleBtn,
            _opacityBtn,
            _compactBtn
        ];

        HudTheme.ApplyRibbonHeaderLayout(
            _headerPanel,
            rowItems,
            ActiveStyle,
            _prefs.Collapsed,
            _collapseBtn,
            _headerEarOverlay);
    }

    private float PanelWidth => _prefs.Collapsed ? NarrowWidth : _prefs.Compact ? CompactWidth : ExpandedWidth;

    private void ApplyLayoutMode()
    {
        _lastRecPred = null;
        _handleStateValid = false;
        bool full = !_prefs.Compact;
        bool spire = ActiveStyle == HudStyle.Spire;
        // Spire ribbon drops the "AI Copilot" title & grip so the parchment banner stays clean and uncluttered.
        _gripLabel.Visible = !spire;
        _titleLabel.Visible = !spire && (full || _prefs.Collapsed);
        _settingsBtn.Visible = full && !_prefs.Collapsed;
        _styleBtn.Visible = full && !_prefs.Collapsed;
        _compactBtn.Visible = !_prefs.Collapsed;
        _compactBtn.Text = HudLocalization.For(_activeLang).CompactButton(_prefs.Compact);
        _collapseBtn.Text = _prefs.Collapsed ? "+" : "-";

        _bodyWell.Visible = !_prefs.Collapsed;
        _modeSwitcherPanel.Visible = full;
        _toolRow.Visible = full;
        _kpiRow.Visible = full;
        _metaLabel.Visible = full;
        _recHeaderRow.Visible = full;
        ApplyRecommendationCount();

        foreach (IHostHudExtension ext in HudExtensionRegistry.Snapshot())
        {
            NotifyExtensionCompactSafe(ext, _prefs.Compact);
        }
        SyncExtensionBoxVisibility();
        _footerLabel.Visible = full;

        _panel.CustomMinimumSize = new Vector2(PanelWidth, 0);
        Callable.From(ApplyHeaderRibbonCurve).CallDeferred();
    }

    private void ApplyRecommendationCount()
    {
        for (int i = 0; i < MaxRecommendations; i++)
        {
            _actionRows[i].SetShown(i < _prefs.ActiveRecommendationCount);
        }
        // An empty box would still add a separation gap below the top row.
        _extraRowsBox.Visible = _actionRows[1].Root.Visible;
    }

    public void UpdateHeader(AiModMode mode, float delaySec, string status)
    {
        if (!IsValid) return;

        bool modeChanged = !_headerInitialized || _currentMode != mode;
        bool delayChanged = !_headerInitialized || MathF.Abs(_currentDelaySec - delaySec) > 0.001f;

        if (modeChanged)
        {
            _currentMode = mode;
            ApplyModeVisuals(mode);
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
            _lastIdleIsError = status.Contains("error", StringComparison.OrdinalIgnoreCase)
                || status.Contains("Missing", StringComparison.OrdinalIgnoreCase)
                || status.Contains("Failed", StringComparison.OrdinalIgnoreCase);
            _idleStatusLabel.AddThemeColorOverride("font_color",
                _lastIdleIsError ? HudTheme.GetDangerColor(ActiveStyle) : HudTheme.GetTextSecondary(ActiveStyle));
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
        bool preview = false,
        bool previewAllowsStep = false)
    {
        if (!IsValid) return;

        SyncLanguageIfNeeded();
        HudStyle style = ActiveStyle;
        bool showBadgesNow = showFloatingBadges && (_prefs.ShowFloatingBadges || ShowWinRateBadges);
        bool unchanged = _activeSection.Visible
            && ReferenceEquals(pred, _lastRecPred)
            && stateKey == _lastRecStateKey
            && decision.Kind == _lastRecKind
            && decision.Actions.Count == _lastRecActionCount
            && totalFloor == _lastRecFloor
            && string.Equals(alertBanner, _lastRecBanner, StringComparison.Ordinal)
            && alertIsError == _lastRecBannerIsError
            && preview == _lastRecPreview
            && previewAllowsStep == _lastRecPreviewAllowsStep
            && ReferenceEquals(forecast, _lastRecForecast)
            && showBadgesNow == _lastRecShowBadges
            && ShowWinRateBadges == _lastRecShowWinBadges
            && style == _lastRecStyle
            && string.Equals(_activeLang, _lastRecLang, StringComparison.Ordinal)
            && _prefs.ActiveRecommendationCount == _lastRecCount
            && _prefs.Collapsed == _lastRecCollapsed
            && _prefs.Compact == _lastRecCompact
            && string.Equals(modelTag, _lastRecModelTag, StringComparison.Ordinal);

        if (unchanged)
        {
            if (!showBadgesNow)
            {
                return;
            }
            // Refresh floating anchor controls at a reduced cadence (or immediately if an anchor control vanished)
            // instead of running full scene-tree searches every 150ms while the player is thinking.
            ulong nowMs = Time.GetTicksMsec();
            bool anyInvalid = false;
            for (int i = 0; i < _screenAnchors.Count; i++)
            {
                Control ctrl = _screenAnchors[i].Control;
                if (!GodotObject.IsInstanceValid(ctrl) || !ctrl.IsVisibleInTree())
                {
                    anyInvalid = true;
                    break;
                }
            }
            if (!anyInvalid && nowMs - _lastAnchorCollectMs < 450)
            {
                return;
            }
            _lastAnchorCollectMs = nowMs;
            int effSeat = localSeat >= 0 ? localSeat : (decision.ActingSeat >= 0 ? decision.ActingSeat : -1);
            _screenAnchors.Clear();
            _screenAnchors.AddRange(
                SpireUiAnchors.Collect(decision, pred.Probabilities, pred.BestAction, effSeat, forecast));
            _targetedActions.Clear();
            _targetedActions.AddRange(
                SpireUiAnchors.CollectTargeted(decision, pred.Probabilities, effSeat, forecast));
            RenderBadges();
            return;
        }

        _lastRecPred = pred;
        _lastRecStateKey = stateKey;
        _lastRecKind = decision.Kind;
        _lastRecActionCount = decision.Actions.Count;
        _lastRecFloor = totalFloor;
        _lastRecBanner = alertBanner;
        _lastRecBannerIsError = alertIsError;
        _lastRecPreview = preview;
        _lastRecPreviewAllowsStep = previewAllowsStep;
        _lastRecForecast = forecast;
        _lastRecShowBadges = showBadgesNow;
        _lastRecShowWinBadges = ShowWinRateBadges;
        _lastRecStyle = style;
        _lastRecLang = _activeLang;
        _lastRecCount = _prefs.ActiveRecommendationCount;
        _lastRecCollapsed = _prefs.Collapsed;
        _lastRecCompact = _prefs.Compact;
        _lastRecModelTag = modelTag;

        HudStrings s = HudLocalization.For(_activeLang);

        bool wasActive = _activeSection.Visible;
        _idleCard.Visible = false;
        _activeSection.Visible = true;
        _preview = preview;
        bool blockStep = preview && !previewAllowsStep;
        _stepBtn.Disabled = blockStep;
        _kpiRow.Modulate = preview ? new Color(1f, 1f, 1f, 0.58f) : Colors.White;

        if (blockStep)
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
            _lastPredValue = pred.Value;
            _kpiValue.SetValue($"{pred.Value:+0.00;-0.00}", HudTheme.GetValueColor(pred.Value, _activeLang, style));
            // Some co-op models have no usable win probability / floors forecast (NaN).
            if (float.IsFinite(pred.WinProbability))
            {
                float winPct = Math.Clamp(pred.WinProbability, 0f, 1f);
                _kpiWin.SetValue($"{winPct * 100f:0.0}%", HudTheme.GetWinRateColor(winPct, _activeLang, style));
                _kpiFloors.SetValue(s.FormatRemFloors(MathF.Max(0f, pred.PredictedRemainingFloors)), HudTheme.GetAdvisorColor(style));
                _lastWinPct = winPct;
                if (!preview)
                {
                    _winDelta.Observe(winPct, stateKey);
                }
                _kpiWin.SetDelta(ShownWinDelta, _activeLang, style);
            }
            else
            {
                Color primary = HudTheme.GetTextPrimary(style);
                _kpiWin.SetValue("-", primary);
                _kpiFloors.SetValue("-", primary);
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
            _lastHpRatio = hpRatio;
            _lastShowingFloor = false;
            int estHp = (int)MathF.Round(hpRatio * playerMaxHp);
            _kpiHp.SetCaption(s.KpiEstHp);
            _kpiHp.SetValue($"{estHp}/{playerMaxHp}", HudTheme.GetWinRateColor(hpRatio, _activeLang, style));
        }
        else if (evaluated || decision.Kind != DecisionKind.Combat)
        {
            _lastHpRatio = float.NaN;
            _lastShowingFloor = true;
            _kpiHp.SetCaption(s.KpiFloor);
            _kpiHp.SetValue(s.FormatFloorShort(totalFloor), HudTheme.GetGoldAccent(style));
        }

        string mpPart = playerCount > 1 ? $" · {s.FormatCoop(playerCount)}" : string.Empty;
        string modelPart = string.IsNullOrEmpty(modelTag) ? string.Empty : $" · {modelTag}";
        string latencyPart = evaluated && inferMs > 0 ? $" · {inferMs:0.0}ms" : string.Empty;
        _metaLabel.Text = $"{Labels.Kind(decision.Kind)} · {s.FormatFloorShort(totalFloor)}{mpPart}{modelPart}{latencyPart}";
        _metaLabel.TooltipText = _metaLabel.Text;

        if (!_prefs.Collapsed)
        {
            bool inCombatNow = CombatManager.Instance?.IsInProgress == true;
            BlacklistScope activeScope = SharedAcquisitionBlacklist.Current.Scope;
            List<(int ActionId, float Probability)> top = TopActions(pred.Probabilities, MaxRecommendations);
            for (int i = 0; i < MaxRecommendations; i++)
            {
                if (i < top.Count && top[i].ActionId < decision.Actions.Count)
                {
                    (int actionId, float prob) = top[i];
                    string label = Labels.Of(decision, actionId);
                    bool isBest = actionId == pred.BestAction || (i == 0 && pred.BestAction < 0);
                    WinForecast? predicted = forecast != null && forecast.TryGetValue(actionId, out WinForecast d) ? d : null;
                    (BlacklistItemKind Kind, string Id)? quickBan = SpireUxBanHelper.TryGetQuickBanTarget(
                        decision, actionId, inCombatNow, activeScope, out BlacklistItemKind banKind, out string banId, out _)
                        ? (banKind, banId)
                        : null;
                    _actionRows[i].Bind(actionId, label, prob, isBest, s, predicted, _activeLang, style, quickBan);
                    if (preview)
                    {
                        _actionRows[i].SetInteractive(!blockStep, dimmed: true);
                    }
                }
                else
                {
                    _actionRows[i].HideRow();
                }
            }
            ApplyRecommendationCount();
        }

        if (!wasActive)
        {
            Callable.From(ResetAndClampLayout).CallDeferred();
        }

        if (!showBadgesNow)
        {
            ClearBadges();
            return;
        }

        _lastAnchorCollectMs = Time.GetTicksMsec();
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
            StyleBox badgeStyle = rec.IsTop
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
            SetForecast(forecastLabel, winRate ? rec.Forecast : null, _activeLang, ActiveStyle);
            if (_preview && forecastLabel.Visible)
            {
                forecastLabel.AddThemeColorOverride("font_color", HudTheme.GetTextMuted(ActiveStyle));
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
                    HudTheme.GetFloatingBadgeTextColor(ActiveStyle, rec.IsTop, rec.Probability, _preview));
            }
            // Resize once per content update instead of forcing layout invalidation every frame in PlaceBadges.
            badge.ResetSize();
            Vector2 badgeSize = badge.GetCombinedMinimumSize();
            _badgeSizes[i] = new Vector2(MathF.Max(46f, badgeSize.X), MathF.Max(22f, badgeSize.Y));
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
            Vector2 sz = _badgeSizes[i];
            float bw = sz.X;
            float bh = sz.Y;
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
        else if (!GodotObject.IsInstanceValid(_framePool[index].Root) || _framePool[index].Root.IsQueuedForDeletion())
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
        Color color = _preview ? HudTheme.GetTextMuted(ActiveStyle)
            : rec.Discard ? HudTheme.GetDangerColor(ActiveStyle)
            : HudTheme.GetGoldAccent(ActiveStyle);
        ink.Draw((holder != null ? rec.Control.Size : rect.Size) + padding * 2f, color);
        frame.Modulate = new Color(1f, 1f, 1f, _preview ? 0.8f : pulse);
        frame.Visible = true;
    }

    private void HideFrames(int from)
    {
        for (int i = from; i < _framePool.Count; i++)
        {
            Control root = _framePool[i].Root;
            if (!GodotObject.IsInstanceValid(root) || root.IsQueuedForDeletion())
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
        _lastRecPred = null;

        bool wasActive = _activeSection.Visible;
        _activeSection.Visible = false;
        _alertBannerPanel.Visible = false;
        _idleCard.Visible = true;
        _stepBtn.Disabled = _currentMode == AiModMode.Off;

        if (!string.Equals(_lastIdleStatus, status, StringComparison.Ordinal))
        {
            _lastIdleStatus = status;
            _idleStatusLabel.Text = status;
            _lastIdleIsError = status.Contains("error", StringComparison.OrdinalIgnoreCase)
                || status.Contains("Missing", StringComparison.OrdinalIgnoreCase)
                || status.Contains("Failed", StringComparison.OrdinalIgnoreCase);
            _idleStatusLabel.AddThemeColorOverride("font_color",
                _lastIdleIsError ? HudTheme.GetDangerColor(ActiveStyle) : HudTheme.GetTextSecondary(ActiveStyle));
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
        _lastRecPred = null;
        Color primary = HudTheme.GetTextPrimary(ActiveStyle);
        _kpiWin.SetValue("-", primary);
        _kpiValue.SetValue("-", primary);
        _kpiHp.SetValue("-", primary);
        _kpiFloors.SetValue("-", primary);
        _lastWinPct = float.NaN;
        _lastPredValue = float.NaN;
        _lastHpRatio = float.NaN;
        _lastShowingFloor = false;
        ResetWinDelta();
        RefreshCompactBadgeText();
    }

    /// <summary>Drops the comparison baseline, e.g. after the AI was paused and many steps went unevaluated.</summary>
    public void ResetWinDelta()
    {
        if (!IsValid) return;
        _winDelta.Reset();
        _kpiWin.SetDelta(float.NaN, _activeLang, ActiveStyle);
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
            _alertBannerPanel.AddThemeStyleboxOverride("panel", HudTheme.CreateBannerStyle(ActiveStyle, isError));
            _alertBannerLabel.AddThemeColorOverride("font_color", HudTheme.GetBannerTextColor(ActiveStyle, isError));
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
        _settingsBtn.Text = s.SettingsButton;
        _settingsBtn.TooltipText = s.SettingsTooltip;
        _styleBtn.Text = s.StyleButton(ActiveStyle);
        _styleBtn.TooltipText = s.StyleTooltip;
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
        _resizeTopHandle.TooltipText = s.ResizeTooltip;
        _resizeBottomHandle.TooltipText = s.ResizeTooltip;

        _recHeadingLabel.Text = s.RecHeading;
        _recHintLabel.Text = s.RecHint;
        _footerLabel.Text = s.FooterHint;
        RefreshCompactBadgeText();
        ApplyStyle();
    }

    public void RefreshBlacklistUi()
    {
        if (!IsValid)
        {
            return;
        }
        Callable.From(() =>
        {
            if (!IsValid)
            {
                return;
            }
            _lastRecPred = null;
        }).CallDeferred();
    }

    private void ToggleSettingsPanel()
    {
        Node? root = _layer.GetTree()?.Root ?? _layer.GetParent();
        if (root != null)
        {
            SettingsOverlayPanel.Toggle(root, ActiveStyle, _activeLang);
        }
    }

    private static void QuickBanFromRow(BlacklistItemKind kind, string id)
    {
        AcquisitionBlacklist updated = SharedAcquisitionBlacklist.Current.Clone();
        if (updated.SetBanned(kind, id, true))
        {
            PlayerAiMod.SaveBlacklist(updated);
            GD.Print($"[Sts2AiAutoPlay] Quick-blacklisted {kind}: {id}");
        }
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
        HudStyle style = ActiveStyle;
        Color accent = HudTheme.GetModeAccent(_currentMode, style);
        _panel.AddThemeStyleboxOverride("panel", HudTheme.CreateMainPanelStyle(style, accent, _isDragging, _prefs.Collapsed));
        _headerPanel.AddThemeStyleboxOverride("panel", HudTheme.CreateHeaderStyle(style, _isDragging, _prefs.Collapsed));
        ApplyPanelOpacity();
    }

    /// <summary>Shrinks the footer of longer languages until it fits on its one line.</summary>
    private void FitFooterFont()
    {
        var fit = (_footerLabel.Text, _footerLabel.Size.X, ActiveStyle);
        if (fit == _footerFit || !_footerLabel.IsVisibleInTree())
        {
            return;
        }
        _footerFit = fit;

        Font font = _footerLabel.GetThemeFont("font");
        int size = FooterFontSize;
        while (size > MinFooterFontSize
            && font.GetStringSize(_footerLabel.Text, HorizontalAlignment.Left, -1f, size).X > _footerLabel.Size.X)
        {
            size--;
        }
        _footerLabel.AddThemeFontSizeOverride("font_size", size);
    }

    private Control CreateResizeHandle(int edge, HudStrings strings)
    {
        var handle = new Control
        {
            Visible = false,
            MouseFilter = Control.MouseFilterEnum.Stop,
            MouseDefaultCursorShape = Control.CursorShape.Vsize,
            TooltipText = strings.ResizeTooltip
        };
        handle.GuiInput += @event => OnResizeGuiInput(handle, edge, @event);
        _layer.AddChild(handle);
        return handle;
    }

    private void PlaceResizeHandles()
    {
        // A collapsed panel has no list to change.
        bool resizable = !_prefs.Collapsed && _activeSection.Visible;
        Rect2 rect = _panel.GetGlobalRect();
        if (_handleStateValid && resizable == _lastHandleResizable && rect.IsEqualApprox(_lastHandlePanelRect))
        {
            return;
        }
        _handleStateValid = true;
        _lastHandleResizable = resizable;
        _lastHandlePanelRect = rect;

        var size = new Vector2(rect.Size.X, ResizeGripHeight);
        var half = new Vector2(0f, ResizeGripHeight / 2f);

        _resizeTopHandle.Visible = resizable;
        _resizeTopHandle.Size = size;
        _resizeTopHandle.Position = rect.Position - half;
        _resizeBottomHandle.Visible = resizable;
        _resizeBottomHandle.Size = size;
        _resizeBottomHandle.Position = new Vector2(
            rect.Position.X,
            rect.End.Y - HudTheme.GetPanelBottomInset(ActiveStyle, rect.Size.Y)) - half;
    }

    private void OnResizeGuiInput(Control handle, int edge, InputEvent @event)
    {
        if (@event is InputEventMouseButton { ButtonIndex: MouseButton.Left } mb)
        {
            if (mb.Pressed)
            {
                _resizeEdge = edge;
                _resizeStartY = mb.GlobalPosition.Y;
                _resizeStartTop = _panel.Position.Y;
                _resizeStartBottom = _panel.Position.Y + _panel.Size.Y;
                _resizeRowStep = MathF.Max(20f, _actionRows[0].Root.Size.Y + RecommendationSpacing);
                _resizeStartShown = 0;
                for (int i = 0; i < MaxRecommendations; i++)
                {
                    if (_actionRows[i].Root.Visible) _resizeStartShown++;
                }
                _resizeStartCount = _prefs.ActiveRecommendationCount;
                ApplyPanelOpacity();
            }
            else if (_resizeEdge != 0)
            {
                FinishResize();
            }
            handle.AcceptEvent();
        }
        else if (@event is InputEventMouseMotion motion && _resizeEdge != 0)
        {
            int steps = (int)MathF.Round(_resizeEdge * (motion.GlobalPosition.Y - _resizeStartY) / _resizeRowStep);
            int count = HudPreferences.ResizeRecommendationCount(_resizeStartCount, _resizeStartShown, steps);
            if (count != _prefs.ActiveRecommendationCount)
            {
                _prefs.ActiveRecommendationCount = count;
                ApplyRecommendationCount();
                _panel.ResetSize();
            }
            handle.AcceptEvent();
        }
    }

    private void FinishResize()
    {
        _resizeEdge = 0;
        if (MathF.Abs(_panel.Position.Y - _resizeStartTop) > 0.5f)
        {
            _prefs.HasCustomPosition = true;
        }
        SetClampedPanelPosition(_panel.Position.X, _panel.Position.Y);
        if (_prefs.HasCustomPosition)
        {
            _prefs.PosX = _panel.Position.X;
            _prefs.PosY = _panel.Position.Y;
        }
        ApplyPanelOpacity();
        SavePreferences();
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
        ApplyHeaderRibbonCurve();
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
        HudStyle style = ActiveStyle;
        _winBadgesBtn.TooltipText = s.WinBadgesTooltip;
        _winBadgesBtn.Text = s.WinBadgesButton(ShowWinRateBadges);
        HudTheme.ApplyToggleStyle(_winBadgesBtn, ShowWinRateBadges, style);
        _probBadgesBtn.TooltipText = s.ProbBadgesTooltip;
        _probBadgesBtn.Text = s.ProbBadgesButton(_prefs.ShowFloatingBadges);
        HudTheme.ApplyToggleStyle(_probBadgesBtn, _prefs.ShowFloatingBadges, style);
    }

    private float ShownWinDelta => _winDelta.PointsAtLeast(HudPreferences.GetDeltaThreshold(_prefs.DeltaThresholdIndex));

    private void StepDeltaThreshold(int step)
    {
        _prefs.DeltaThresholdIndex = HudPreferences.NormalizeDeltaThresholdIndex(_prefs.DeltaThresholdIndex + step);
        RefreshDeltaButtonText();
        _kpiWin.SetDelta(ShownWinDelta, _activeLang, ActiveStyle);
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

    private float TargetPanelAlpha => _isDragging || _resizeEdge != 0 || (_isPanelHovered && !_isPreviewingOpacity)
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
            return new HudPreferences().Sanitize(HudStyle.Spire);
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
            ApplyBadgeLabelEmphasis(badge);

            _badgeRoot.AddChild(badge);
            _badgePool.Add(badge);
            _badgeTiers.Add(-1);
            _badgeSizes.Add(new Vector2(46f, 22f));
        }
    }

    private void ApplyBadgeLabelEmphasis(PanelContainer badge)
    {
        var lines = badge.GetChild(0);
        HudTheme.ApplyLabelEmphasis((Label)lines.GetChild(0), ActiveStyle, _activeLang, bold: true, outlineSize: 2);
        HudTheme.ApplyLabelEmphasis((Label)lines.GetChild(1), ActiveStyle, _activeLang, bold: true, outlineSize: 2);
    }

    private static string FormatDelta(float points) => $"{points:+0.0;-0.0}%";

    /// <summary>Shows a predicted win rate change; hidden when there is none.</summary>
    private static void SetForecast(Label label, WinForecast? forecast, string language, HudStyle style)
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
        Color color = MathF.Abs(points) < 0.05f
            ? HudTheme.GetTextMuted(style)
            : HudTheme.GetChangeColor(points, language, style);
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

            var box = new VBoxContainer();
            box.AddThemeConstantOverride("separation", 1);

            _captionLabel = new Label
            {
                Text = caption,
                HorizontalAlignment = HorizontalAlignment.Center
            };
            _captionLabel.AddThemeFontSizeOverride("font_size", 9);

            _valueLabel = new Label
            {
                Text = "-",
                HorizontalAlignment = HorizontalAlignment.Center
            };
            _valueLabel.AddThemeFontSizeOverride("font_size", 12);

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

        public void ApplyStyle(HudStyle style, string language)
        {
            bool spire = style == HudStyle.Spire;
            Root.AddThemeStyleboxOverride("panel", HudTheme.CreateInfoStyle(style, radius: 7, padX: 6, padY: 5));
            _captionLabel.AddThemeFontSizeOverride("font_size", spire ? 10 : 9);
            _captionLabel.AddThemeColorOverride("font_color", HudTheme.GetTextMuted(style));
            _valueLabel.AddThemeFontSizeOverride("font_size", spire ? 13 : 12);
            _deltaLabel.AddThemeFontSizeOverride("font_size", spire ? 10 : 9);
            HudTheme.ApplyLabelEmphasis(_captionLabel, style, language, bold: false);
            HudTheme.ApplyLabelEmphasis(_valueLabel, style, language, bold: true, outlineSize: 1);
            HudTheme.ApplyLabelEmphasis(_deltaLabel, style, language, bold: true);
        }

        public void SetDelta(float points, string language, HudStyle style)
        {
            _deltaLabel.Visible = float.IsFinite(points);
            if (!_deltaLabel.Visible)
            {
                return;
            }

            _deltaLabel.Text = FormatDelta(points);
            Color color = HudTheme.GetChangeColor(points, language, style);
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
            SetValueColor(color);
        }

        public void SetValueColor(Color color)
        {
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
        private readonly Action<BlacklistItemKind, string> _onQuickBan;

        private int _actionId = -1;
        private (BlacklistItemKind Kind, string Id)? _quickBanTarget;
        private bool _isTop;
        private bool _isHovered;
        private bool _interactive = true;
        private HudStyle _style = HudStyle.Spire;
        private string _language = HudStrings.FallbackLanguage;
        private WinForecast? _lastForecast;

        public ActionRowView(int rank, Action<int> onClick, Action<BlacklistItemKind, string> onQuickBan)
        {
            _onClick = onClick;
            _onQuickBan = onQuickBan;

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
                HudTheme.ApplyActionRowStyle(Root, _isTop, isHovered: true, _style);
            };
            Root.MouseExited += () =>
            {
                _isHovered = false;
                HudTheme.ApplyActionRowStyle(Root, _isTop, isHovered: false, _style);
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

        public void ApplyStyle(HudStyle style, string language)
        {
            _style = style;
            _language = language;
            PaintRowVisuals();
            if (_forecastLabel.Visible)
            {
                SetForecast(_forecastLabel, _lastForecast, _language, _style);
            }
        }

        public void Bind(int actionId, string label, float probability, bool isTop, HudStrings strings,
            WinForecast? forecast, string language, HudStyle style,
            (BlacklistItemKind Kind, string Id)? quickBanTarget = null)
        {
            bool wasEmpty = _actionId < 0;
            _actionId = actionId;
            _quickBanTarget = quickBanTarget;
            _interactive = true;
            _lastForecast = forecast;
            Root.MouseDefaultCursorShape = Control.CursorShape.PointingHand;
            Root.Modulate = Colors.White;
            // A row going interactive again under a resting cursor gets no MouseEntered, so look.
            bool hovered = Root.IsVisibleInTree() && Root.GetGlobalRect().HasPoint(Root.GetGlobalMousePosition());
            bool styleDirty = wasEmpty || _isTop != isTop || _isHovered != hovered
                || _style != style || _language != language;
            _isTop = isTop;
            _isHovered = hovered;
            _style = style;
            _language = language;

            float pct = Math.Clamp(probability * 100f, 0f, 100f);
            _nameLabel.Text = label;
            _probLabel.Text = $"{pct:0.0}%";
            _bar.Value = pct;
            Root.TooltipText = quickBanTarget.HasValue
                ? strings.RecRowTooltipBannable(label, pct)
                : strings.RecRowTooltip(label, pct);
            SetForecast(_forecastLabel, forecast, language, style);
            if (_forecastLabel.Visible)
            {
                Root.TooltipText += "\n" + strings.ForecastTooltip;
            }

            if (styleDirty)
            {
                PaintRowVisuals();
            }
        }

        /// <summary>A bound row beyond the list length stays hidden, ready for the list to grow.</summary>
        public void SetShown(bool shown) => Root.Visible = shown && _actionId >= 0;

        private void PaintRowVisuals()
        {
            HudTheme.ApplyActionRowStyle(Root, _isTop, _isHovered, _style);
            HudTheme.ApplyProgressBarStyle(_bar, _isTop, _style);
            _rankLabel.AddThemeColorOverride("font_color", HudTheme.GetActionRankColor(_style, _isTop));
            _nameLabel.AddThemeColorOverride("font_color", HudTheme.GetActionNameColor(_style, _isTop));
            _probLabel.AddThemeColorOverride("font_color", HudTheme.GetActionProbColor(_style, _isTop));
            int rowOutline = _style == HudStyle.Spire ? 2 : 0;
            HudTheme.ApplyLabelEmphasis(_rankLabel, _style, _language, bold: true, outlineSize: rowOutline);
            HudTheme.ApplyLabelEmphasis(_nameLabel, _style, _language, bold: _isTop, outlineSize: rowOutline);
            HudTheme.ApplyLabelEmphasis(_probLabel, _style, _language, bold: true, outlineSize: rowOutline);
            HudTheme.ApplyLabelEmphasis(_forecastLabel, _style, _language, bold: true, outlineSize: rowOutline);
        }

        public void SetInteractive(bool enabled, bool? dimmed = null)
        {
            bool isDimmed = dimmed ?? !enabled;
            _interactive = enabled;
            Root.MouseDefaultCursorShape = enabled ? Control.CursorShape.PointingHand : Control.CursorShape.Arrow;
            Root.Modulate = isDimmed ? new Color(1f, 1f, 1f, 0.58f) : Colors.White;
            if (!enabled && _isHovered)
            {
                _isHovered = false;
                HudTheme.ApplyActionRowStyle(Root, _isTop, isHovered: false, _style);
            }
        }

        public void HideRow()
        {
            _actionId = -1;
            _quickBanTarget = null;
            _isHovered = false;
            _interactive = false;
            _lastForecast = null;
            Root.Visible = false;
        }

        private void OnGuiInput(InputEvent @event)
        {
            if (@event is not InputEventMouseButton { Pressed: true } mb || _actionId < 0)
            {
                return;
            }
            if (_interactive && mb.ButtonIndex == MouseButton.Left)
            {
                _onClick(_actionId);
                Root.AcceptEvent();
            }
            else if (mb.ButtonIndex == MouseButton.Right && _quickBanTarget is { } target)
            {
                _onQuickBan(target.Kind, target.Id);
                Root.AcceptEvent();
            }
        }
    }
}
