using System;
using System.Collections.Generic;
using Godot;
using Sts2Rl.Inference;
using Sts2Rl.SpireObs;
using Sts2Rl.SpireObs.Ui;

namespace Sts2AiAutoPlay;

/// <summary>
/// Standalone modal Settings window (CanvasLayer 125) reachable from both the in-run AI HUD header button
/// and the game's native Settings screen (including on the main menu before a run starts).
/// </summary>
public sealed class SettingsOverlayPanel
{
    private enum FilterTab
    {
        All = 0,
        Relics = 1,
        Cards = 2,
        Banned = 3
    }

    private const int MaxRenderedRows = 80;

    private static SettingsOverlayPanel? _active;

    private readonly CanvasLayer _layer;
    private readonly ColorRect _backdrop;
    private readonly PanelContainer _dialog;
    private readonly Label _titleLabel;
    private readonly Button _closeBtn;
    private readonly Label _blacklistHeadingLabel;
    private readonly Label _blacklistSubtitleLabel;
    private readonly Label _scopeLabel;
    private readonly Button _scopePermanentBtn;
    private readonly Button _scopeAllBtn;
    private readonly Label _scopeHintLabel;
    private readonly Button _tabAllBtn;
    private readonly Button _tabRelicsBtn;
    private readonly Button _tabCardsBtn;
    private readonly Button _tabBannedBtn;
    private readonly LineEdit _searchEdit;
    private readonly Label _summaryLabel;
    private readonly Button _clearBtn;
    private readonly VBoxContainer _listBox;
    private readonly HBoxContainer _customAddRow;
    private readonly Button _addCustomRelicBtn;
    private readonly Button _addCustomCardBtn;

    private readonly List<CatalogItemEntry> _catalog;
    private FilterTab _activeTab = FilterTab.All;
    private string _searchQuery = string.Empty;
    private HudStyle _style;
    private string _lang;

    public static bool IsOpen => _active != null && GodotObject.IsInstanceValid(_active._layer);

    public static void Open(Node hostRoot, HudStyle style, string? language = null)
    {
        if (IsOpen)
        {
            _active!.RefreshThemeAndData(style, language ?? HudLocalization.DetectGameLanguage());
            return;
        }
        try
        {
            _active = new SettingsOverlayPanel(hostRoot, style, language ?? HudLocalization.DetectGameLanguage());
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2AiAutoPlay] Failed to open Settings panel: {ex.Message}");
            _active = null;
        }
    }

    public static void Toggle(Node hostRoot, HudStyle style, string? language = null)
    {
        if (IsOpen)
        {
            Close();
        }
        else
        {
            Open(hostRoot, style, language);
        }
    }

    public static void Close()
    {
        SettingsOverlayPanel? panel = _active;
        _active = null;
        panel?.Dispose();
    }

    public static void NotifyThemeChanged(HudStyle style, string language)
    {
        if (IsOpen)
        {
            _active!.RefreshThemeAndData(style, language);
        }
    }

    private SettingsOverlayPanel(Node hostRoot, HudStyle style, string language)
    {
        _style = style;
        _lang = language;
        _catalog = ModelCatalogHelper.CollectAll(PlayerAiMod.ActiveVocab);
        HudStrings s = HudLocalization.For(_lang);

        _layer = new CanvasLayer
        {
            Name = "Sts2AiSettingsLayer",
            Layer = 125
        };

        _backdrop = new ColorRect
        {
            Color = new Color(0f, 0f, 0f, 0.56f),
            MouseFilter = Control.MouseFilterEnum.Stop
        };
        _backdrop.SetAnchorsPreset(Control.LayoutPreset.FullRect);
        _backdrop.GuiInput += OnBackdropGuiInput;
        _layer.AddChild(_backdrop);

        var center = new CenterContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        center.SetAnchorsPreset(Control.LayoutPreset.FullRect);
        _layer.AddChild(center);

        _dialog = new PanelContainer
        {
            CustomMinimumSize = new Vector2(560, 520),
            MouseFilter = Control.MouseFilterEnum.Stop
        };
        _dialog.GuiInput += OnDialogGuiInput;
        center.AddChild(_dialog);

        var margin = new MarginContainer();
        margin.AddThemeConstantOverride("margin_left", 16);
        margin.AddThemeConstantOverride("margin_right", 16);
        margin.AddThemeConstantOverride("margin_top", 14);
        margin.AddThemeConstantOverride("margin_bottom", 14);
        _dialog.AddChild(margin);

        var rootBox = new VBoxContainer();
        rootBox.AddThemeConstantOverride("separation", 10);
        margin.AddChild(rootBox);

        // Header row
        var headerRow = new HBoxContainer();
        headerRow.AddThemeConstantOverride("separation", 8);
        _titleLabel = new Label
        {
            Text = s.SettingsTitle,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            VerticalAlignment = VerticalAlignment.Center
        };
        _titleLabel.AddThemeFontSizeOverride("font_size", 17);
        headerRow.AddChild(_titleLabel);

        _closeBtn = new Button
        {
            Text = s.SettingsClose,
            CustomMinimumSize = new Vector2(68, 28)
        };
        _closeBtn.Pressed += Close;
        headerRow.AddChild(_closeBtn);
        rootBox.AddChild(headerRow);

        // Blacklist heading & subtitle
        _blacklistHeadingLabel = new Label
        {
            Text = s.BlacklistHeading
        };
        _blacklistHeadingLabel.AddThemeFontSizeOverride("font_size", 14);
        rootBox.AddChild(_blacklistHeadingLabel);

        _blacklistSubtitleLabel = new Label
        {
            Text = s.BlacklistSubtitle,
            AutowrapMode = TextServer.AutowrapMode.WordSmart
        };
        _blacklistSubtitleLabel.AddThemeFontSizeOverride("font_size", 11);
        rootBox.AddChild(_blacklistSubtitleLabel);

        // Scope row
        var scopeCard = new PanelContainer();
        var scopeBox = new VBoxContainer();
        scopeBox.AddThemeConstantOverride("separation", 6);
        scopeCard.AddChild(scopeBox);

        var scopeRow = new HBoxContainer();
        scopeRow.AddThemeConstantOverride("separation", 8);
        _scopeLabel = new Label
        {
            Text = s.BlacklistScopeLabel,
            VerticalAlignment = VerticalAlignment.Center
        };
        _scopeLabel.AddThemeFontSizeOverride("font_size", 12);
        scopeRow.AddChild(_scopeLabel);

        _scopePermanentBtn = new Button
        {
            Text = s.BlacklistScopePermanent,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(0, 26)
        };
        _scopePermanentBtn.Pressed += () => SetScope(BlacklistScope.PermanentOnly);
        scopeRow.AddChild(_scopePermanentBtn);

        _scopeAllBtn = new Button
        {
            Text = s.BlacklistScopeAll,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(0, 26)
        };
        _scopeAllBtn.Pressed += () => SetScope(BlacklistScope.AllAcquisitions);
        scopeRow.AddChild(_scopeAllBtn);
        scopeBox.AddChild(scopeRow);

        _scopeHintLabel = new Label
        {
            AutowrapMode = TextServer.AutowrapMode.WordSmart
        };
        _scopeHintLabel.AddThemeFontSizeOverride("font_size", 11);
        scopeBox.AddChild(_scopeHintLabel);
        rootBox.AddChild(scopeCard);

        // Filter tabs row
        var tabRow = new HBoxContainer();
        tabRow.AddThemeConstantOverride("separation", 6);
        _tabAllBtn = CreateTabButton(FilterTab.All, s.BlacklistFilterAll);
        _tabRelicsBtn = CreateTabButton(FilterTab.Relics, s.BlacklistFilterRelics);
        _tabCardsBtn = CreateTabButton(FilterTab.Cards, s.BlacklistFilterCards);
        _tabBannedBtn = CreateTabButton(FilterTab.Banned, s.BlacklistFilterBanned(0));
        tabRow.AddChild(_tabAllBtn);
        tabRow.AddChild(_tabRelicsBtn);
        tabRow.AddChild(_tabCardsBtn);
        tabRow.AddChild(_tabBannedBtn);
        rootBox.AddChild(tabRow);

        // Search row
        _searchEdit = new LineEdit
        {
            PlaceholderText = s.BlacklistSearchPlaceholder,
            ClearButtonEnabled = true,
            CustomMinimumSize = new Vector2(0, 30)
        };
        _searchEdit.TextChanged += OnSearchChanged;
        _searchEdit.GuiInput += OnDialogGuiInput;
        rootBox.AddChild(_searchEdit);

        // Summary + Clear row
        var summaryRow = new HBoxContainer();
        summaryRow.AddThemeConstantOverride("separation", 8);
        _summaryLabel = new Label
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            VerticalAlignment = VerticalAlignment.Center
        };
        _summaryLabel.AddThemeFontSizeOverride("font_size", 11);
        summaryRow.AddChild(_summaryLabel);

        _clearBtn = new Button
        {
            Text = s.BlacklistClearButton,
            CustomMinimumSize = new Vector2(72, 24)
        };
        _clearBtn.Pressed += ClearAllBans;
        summaryRow.AddChild(_clearBtn);
        rootBox.AddChild(summaryRow);

        // Custom ID fallback row (shown when search text does not exactly match any loaded ID)
        _customAddRow = new HBoxContainer
        {
            Visible = false
        };
        _customAddRow.AddThemeConstantOverride("separation", 6);
        _addCustomRelicBtn = new Button
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(0, 26)
        };
        _addCustomRelicBtn.Pressed += () => AddCustomId(BlacklistItemKind.Relic);
        _addCustomCardBtn = new Button
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(0, 26)
        };
        _addCustomCardBtn.Pressed += () => AddCustomId(BlacklistItemKind.Card);
        _customAddRow.AddChild(_addCustomRelicBtn);
        _customAddRow.AddChild(_addCustomCardBtn);
        rootBox.AddChild(_customAddRow);

        // Scrollable catalog list
        var listFrame = new PanelContainer
        {
            SizeFlagsVertical = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(0, 250)
        };
        var scroll = new ScrollContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            SizeFlagsVertical = Control.SizeFlags.ExpandFill,
            HorizontalScrollMode = ScrollContainer.ScrollMode.Disabled
        };
        _listBox = new VBoxContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill
        };
        _listBox.AddThemeConstantOverride("separation", 4);
        scroll.AddChild(_listBox);
        listFrame.AddChild(scroll);
        rootBox.AddChild(listFrame);

        ApplyStyle(scopeCard, listFrame);
        RefreshContent();

        hostRoot.AddChild(_layer);
        SharedAcquisitionBlacklist.Changed += OnExternalBlacklistChanged;
    }

    private Button CreateTabButton(FilterTab tab, string text)
    {
        var btn = new Button
        {
            Text = text,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(0, 26)
        };
        btn.Pressed += () =>
        {
            _activeTab = tab;
            RefreshContent();
        };
        return btn;
    }

    private void RefreshThemeAndData(HudStyle style, string language)
    {
        _style = style;
        _lang = language;
        ApplyDialogTypographyAndColors();
        RefreshContent();
    }

    private void ApplyStyle(PanelContainer scopeCard, PanelContainer listFrame)
    {
        bool spire = _style == HudStyle.Spire;
        _dialog.Theme = HudTheme.GetPanelTheme(_style, _lang);
        _dialog.AddThemeStyleboxOverride("panel", HudTheme.CreateCardStyle(
            _style,
            bg: spire ? new Color(0.145f, 0.130f, 0.112f, 0.98f) : new Color(0.065f, 0.082f, 0.125f, 0.98f),
            border: spire ? new Color(0.70f, 0.58f, 0.36f, 0.95f) : new Color(0.32f, 0.44f, 0.64f, 0.92f),
            radius: 10,
            padX: 0,
            padY: 0));
        scopeCard.AddThemeStyleboxOverride("panel", HudTheme.CreateInfoStyle(_style, radius: 7, padX: 10, padY: 8));
        listFrame.AddThemeStyleboxOverride("panel", HudTheme.CreateInfoStyle(_style, radius: 7, padX: 6, padY: 6));

        var editBg = HudTheme.CreateCardStyle(
            _style,
            bg: spire ? new Color(0.095f, 0.086f, 0.078f, 0.96f) : new Color(0.045f, 0.058f, 0.095f, 0.96f),
            border: spire ? new Color(0.45f, 0.38f, 0.28f, 0.80f) : new Color(0.28f, 0.36f, 0.52f, 0.80f),
            radius: 6,
            padX: 8,
            padY: 4);
        _searchEdit.AddThemeStyleboxOverride("normal", editBg);
        _searchEdit.AddThemeStyleboxOverride("focus", editBg);
        _searchEdit.AddThemeColorOverride("font_color", HudTheme.GetTextPrimary(_style));
        _searchEdit.AddThemeColorOverride("font_placeholder_color", HudTheme.GetTextMuted(_style));

        ApplyDialogTypographyAndColors();
    }

    private void ApplyDialogTypographyAndColors()
    {
        HudStrings s = HudLocalization.For(_lang);
        _dialog.Theme = HudTheme.GetPanelTheme(_style, _lang);
        _titleLabel.Text = s.SettingsTitle;
        _titleLabel.AddThemeColorOverride("font_color", HudTheme.GetGoldAccent(_style));
        HudTheme.ApplyLabelEmphasis(_titleLabel, _style, _lang, bold: true, outlineSize: 2);

        _closeBtn.Text = s.SettingsClose;
        HudTheme.ApplyToolbarButtonStyle(_closeBtn, _style);

        _blacklistHeadingLabel.Text = s.BlacklistHeading;
        _blacklistHeadingLabel.AddThemeColorOverride("font_color", HudTheme.GetTextPrimary(_style));
        HudTheme.ApplyLabelEmphasis(_blacklistHeadingLabel, _style, _lang, bold: true);

        _blacklistSubtitleLabel.Text = s.BlacklistSubtitle;
        _blacklistSubtitleLabel.AddThemeColorOverride("font_color", HudTheme.GetTextSecondary(_style));

        _scopeLabel.Text = s.BlacklistScopeLabel;
        _scopeLabel.AddThemeColorOverride("font_color", HudTheme.GetTextPrimary(_style));
        _scopePermanentBtn.Text = s.BlacklistScopePermanent;
        _scopeAllBtn.Text = s.BlacklistScopeAll;
        _scopeHintLabel.AddThemeColorOverride("font_color", HudTheme.GetTextMuted(_style));

        _tabAllBtn.Text = s.BlacklistFilterAll;
        _tabRelicsBtn.Text = s.BlacklistFilterRelics;
        _tabCardsBtn.Text = s.BlacklistFilterCards;
        _searchEdit.PlaceholderText = s.BlacklistSearchPlaceholder;
        _clearBtn.Text = s.BlacklistClearButton;
        _summaryLabel.AddThemeColorOverride("font_color", HudTheme.GetTextSecondary(_style));

        HudTheme.ApplyToolbarButtonStyle(_clearBtn, _style);
        HudTheme.ApplyToolbarButtonStyle(_addCustomRelicBtn, _style);
        HudTheme.ApplyToolbarButtonStyle(_addCustomCardBtn, _style);
    }

    private void SetScope(BlacklistScope scope)
    {
        AcquisitionBlacklist updated = SharedAcquisitionBlacklist.Current.Clone();
        if (updated.Scope == scope)
        {
            return;
        }
        updated.Scope = scope;
        PlayerAiMod.SaveBlacklist(updated);
    }

    private void ToggleItem(BlacklistItemKind kind, string id)
    {
        AcquisitionBlacklist updated = SharedAcquisitionBlacklist.Current.Clone();
        bool nextState = !updated.IsBanned(kind, id);
        if (updated.SetBanned(kind, id, nextState))
        {
            PlayerAiMod.SaveBlacklist(updated);
        }
    }

    private void ClearAllBans()
    {
        AcquisitionBlacklist updated = SharedAcquisitionBlacklist.Current.Clone();
        if (updated.IsEmpty)
        {
            return;
        }
        updated.Clear();
        PlayerAiMod.SaveBlacklist(updated);
    }

    private void AddCustomId(BlacklistItemKind kind)
    {
        string norm = AcquisitionBlacklist.NormalizeId(_searchQuery);
        if (norm.Length == 0)
        {
            return;
        }
        AcquisitionBlacklist updated = SharedAcquisitionBlacklist.Current.Clone();
        if (updated.SetBanned(kind, norm, true))
        {
            PlayerAiMod.SaveBlacklist(updated);
        }
    }

    private void OnSearchChanged(string text)
    {
        _searchQuery = text?.Trim() ?? string.Empty;
        RefreshContent();
    }

    private void OnExternalBlacklistChanged(AcquisitionBlacklist _)
    {
        if (!GodotObject.IsInstanceValid(_layer))
        {
            return;
        }
        Callable.From(RefreshContent).CallDeferred();
    }

    private void RefreshContent()
    {
        if (!GodotObject.IsInstanceValid(_listBox))
        {
            return;
        }

        HudStrings s = HudLocalization.For(_lang);
        AcquisitionBlacklist current = SharedAcquisitionBlacklist.Current;

        // Scope visuals
        bool isPermanent = current.Scope == BlacklistScope.PermanentOnly;
        HudTheme.ApplyToggleStyle(_scopePermanentBtn, isPermanent, _style);
        HudTheme.ApplyToggleStyle(_scopeAllBtn, !isPermanent, _style);
        _scopeHintLabel.Text = s.BlacklistScopeHint(current.Scope);

        // Tabs & summary
        _tabBannedBtn.Text = s.BlacklistFilterBanned(current.TotalCount);
        HudTheme.ApplyToggleStyle(_tabAllBtn, _activeTab == FilterTab.All, _style);
        HudTheme.ApplyToggleStyle(_tabRelicsBtn, _activeTab == FilterTab.Relics, _style);
        HudTheme.ApplyToggleStyle(_tabCardsBtn, _activeTab == FilterTab.Cards, _style);
        HudTheme.ApplyToggleStyle(_tabBannedBtn, _activeTab == FilterTab.Banned, _style);

        _summaryLabel.Text = current.IsEmpty
            ? s.BlacklistEmpty
            : s.BlacklistSummary(current.TotalCount, current.RelicIds.Count, current.CardIds.Count);
        _clearBtn.Disabled = current.IsEmpty;

        // Build unified list (loaded catalog + any banned IDs from currently unloaded mods)
        var loadedKeys = new HashSet<(BlacklistItemKind, string)>();
        var matches = new List<(CatalogItemEntry Entry, bool Banned, bool Missing)>(128);
        string query = _searchQuery;
        bool hasQuery = query.Length > 0;
        bool exactIdLoaded = false;
        string normQuery = AcquisitionBlacklist.NormalizeId(query);

        for (int i = 0; i < _catalog.Count; i++)
        {
            CatalogItemEntry entry = _catalog[i];
            loadedKeys.Add((entry.Kind, entry.Id));
            if (hasQuery && string.Equals(entry.Id, normQuery, StringComparison.OrdinalIgnoreCase))
            {
                exactIdLoaded = true;
            }
            bool banned = current.IsBanned(entry.Kind, entry.Id);
            if (!PassesFilter(entry.Kind, banned))
            {
                continue;
            }
            if (hasQuery && !MatchesQuery(entry.DisplayName, entry.Id, query))
            {
                continue;
            }
            matches.Add((entry, banned, Missing: false));
        }

        AppendMissingBanned(current.RelicIds, BlacklistItemKind.Relic, loadedKeys, matches, query, hasQuery);
        AppendMissingBanned(current.CardIds, BlacklistItemKind.Card, loadedKeys, matches, query, hasQuery);

        // Sort banned items to the top, then relics before cards, then alphabetical
        matches.Sort(static (a, b) =>
        {
            if (a.Banned != b.Banned)
            {
                return a.Banned ? -1 : 1;
            }
            if (a.Entry.Kind != b.Entry.Kind)
            {
                return a.Entry.Kind == BlacklistItemKind.Relic ? -1 : 1;
            }
            int byName = StringComparer.CurrentCultureIgnoreCase.Compare(a.Entry.DisplayName, b.Entry.DisplayName);
            return byName != 0 ? byName : StringComparer.OrdinalIgnoreCase.Compare(a.Entry.Id, b.Entry.Id);
        });

        // Custom ID fallback row (handy for pre-banning an unloaded mod ID)
        bool showCustomAdd = hasQuery && !exactIdLoaded && normQuery.Length >= 2 && !normQuery.Contains(' ');
        _customAddRow.Visible = showCustomAdd;
        if (showCustomAdd)
        {
            _addCustomRelicBtn.Text = s.BlacklistAddCustomRelic(normQuery);
            _addCustomCardBtn.Text = s.BlacklistAddCustomCard(normQuery);
            _addCustomRelicBtn.Disabled = current.IsRelicBanned(normQuery);
            _addCustomCardBtn.Disabled = current.IsCardBanned(normQuery);
        }

        // Rebuild visible rows
        for (int i = _listBox.GetChildCount() - 1; i >= 0; i--)
        {
            Node child = _listBox.GetChild(i);
            _listBox.RemoveChild(child);
            child.QueueFree();
        }

        if (matches.Count == 0)
        {
            var emptyLbl = new Label
            {
                Text = _activeTab == FilterTab.Banned && !hasQuery ? s.BlacklistEmpty : s.BlacklistNoMatches,
                HorizontalAlignment = HorizontalAlignment.Center,
                AutowrapMode = TextServer.AutowrapMode.WordSmart
            };
            emptyLbl.AddThemeFontSizeOverride("font_size", 12);
            emptyLbl.AddThemeColorOverride("font_color", HudTheme.GetTextMuted(_style));
            _listBox.AddChild(emptyLbl);
            return;
        }

        int renderCount = Math.Min(matches.Count, MaxRenderedRows);
        for (int i = 0; i < renderCount; i++)
        {
            var item = matches[i];
            _listBox.AddChild(BuildItemRow(item.Entry, item.Banned, item.Missing, s));
        }

        if (matches.Count > MaxRenderedRows)
        {
            var moreLbl = new Label
            {
                Text = s.BlacklistTruncatedHint(renderCount, matches.Count),
                HorizontalAlignment = HorizontalAlignment.Center,
                AutowrapMode = TextServer.AutowrapMode.WordSmart
            };
            moreLbl.AddThemeFontSizeOverride("font_size", 11);
            moreLbl.AddThemeColorOverride("font_color", HudTheme.GetTextMuted(_style));
            _listBox.AddChild(moreLbl);
        }
    }

    private void AppendMissingBanned(
        List<string> ids,
        BlacklistItemKind kind,
        HashSet<(BlacklistItemKind, string)> loadedKeys,
        List<(CatalogItemEntry Entry, bool Banned, bool Missing)> matches,
        string query,
        bool hasQuery)
    {
        for (int i = 0; i < ids.Count; i++)
        {
            string id = ids[i];
            if (loadedKeys.Contains((kind, id)))
            {
                continue;
            }
            if (!PassesFilter(kind, banned: true))
            {
                continue;
            }
            if (hasQuery && !MatchesQuery(id, id, query))
            {
                continue;
            }
            matches.Add((new CatalogItemEntry(kind, id, id, IsModded: true), Banned: true, Missing: true));
        }
    }

    private bool PassesFilter(BlacklistItemKind kind, bool banned) => _activeTab switch
    {
        FilterTab.Relics => kind == BlacklistItemKind.Relic,
        FilterTab.Cards => kind == BlacklistItemKind.Card,
        FilterTab.Banned => banned,
        _ => true
    };

    private static bool MatchesQuery(string displayName, string id, string query)
        => displayName.Contains(query, StringComparison.OrdinalIgnoreCase)
            || id.Contains(query, StringComparison.OrdinalIgnoreCase);

    private Control BuildItemRow(CatalogItemEntry entry, bool banned, bool missing, HudStrings s)
    {
        string kindText = entry.Kind == BlacklistItemKind.Relic ? s.BlacklistKindRelic : s.BlacklistKindCard;
        string extraTag = missing
            ? $" [{s.BlacklistKindMissingTag}]"
            : entry.IsModded ? $" [{s.BlacklistKindModTag}]" : string.Empty;
        string mark = banned ? "[X]" : "[ ]";
        string labelText = $"{mark} {entry.DisplayName}  ({kindText}{extraTag} · {entry.Id})";

        var btn = new Button
        {
            Text = labelText,
            Alignment = HorizontalAlignment.Left,
            ClipText = true,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(0, 26),
            TooltipText = $"{entry.DisplayName} ({entry.Id})"
        };
        HudTheme.ApplyToggleStyle(btn, banned, _style);
        btn.AddThemeFontSizeOverride("font_size", 11);
        if (banned)
        {
            btn.AddThemeColorOverride("font_color", HudTheme.GetGoldAccent(_style));
        }
        BlacklistItemKind capturedKind = entry.Kind;
        string capturedId = entry.Id;
        btn.Pressed += () => ToggleItem(capturedKind, capturedId);
        return btn;
    }

    private void OnBackdropGuiInput(InputEvent @event)
    {
        if (@event is InputEventMouseButton { Pressed: true, ButtonIndex: MouseButton.Left })
        {
            Close();
            _backdrop.AcceptEvent();
        }
        else if (@event is InputEventKey { Pressed: true, Keycode: Key.Escape })
        {
            Close();
            _backdrop.AcceptEvent();
        }
    }

    private void OnDialogGuiInput(InputEvent @event)
    {
        if (@event is InputEventKey { Pressed: true, Keycode: Key.Escape })
        {
            Close();
            _dialog.AcceptEvent();
        }
    }

    private void Dispose()
    {
        SharedAcquisitionBlacklist.Changed -= OnExternalBlacklistChanged;
        if (GodotObject.IsInstanceValid(_layer))
        {
            _layer.QueueFree();
        }
    }
}
