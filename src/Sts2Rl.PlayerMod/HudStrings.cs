using System;
using Godot;
using MegaCrit.Sts2.Core.Localization;
using Sts2Rl.Contracts.Observation;

namespace Sts2AiAutoPlay;

internal enum HudLanguage
{
    ZhHans = 0,
    ZhHant = 1,
    En = 2
}

/// <summary>
/// Auto-localized HUD copy synced with the game's active language via LocManager
/// (supports Simplified Chinese 'zhs', Traditional Chinese 'zht', and English fallback).
/// </summary>
internal sealed class HudStrings
{
    public static readonly HudStrings ZhHans = new(HudLanguage.ZhHans);
    public static readonly HudStrings ZhHant = new(HudLanguage.ZhHant);
    public static readonly HudStrings En = new(HudLanguage.En);

    public HudLanguage Language { get; }

    private HudStrings(HudLanguage language)
    {
        Language = language;
    }

    public static HudLanguage DetectGameLanguage()
    {
        string? lang = null;
        try
        {
            lang = LocManager.Instance?.Language;
        }
        catch
        {
            // LocManager may not be initialized yet.
        }

        if (string.IsNullOrWhiteSpace(lang))
        {
            try
            {
                lang = TranslationServer.GetLocale();
            }
            catch
            {
                lang = null;
            }
        }

        return ParseLanguageCode(lang);
    }

    public static HudLanguage ParseLanguageCode(string? code)
    {
        if (string.IsNullOrWhiteSpace(code))
        {
            return HudLanguage.En;
        }

        string norm = code.Trim().ToLowerInvariant().Replace('_', '-');
        if (norm is "zhs" or "zh-hans" or "zh-cn" or "zh-sg" or "zh")
        {
            return HudLanguage.ZhHans;
        }
        if (norm is "zht" or "zh-hant" or "zh-tw" or "zh-hk" or "zh-mo")
        {
            return HudLanguage.ZhHant;
        }
        if (norm.StartsWith("zh", StringComparison.Ordinal))
        {
            return norm.Contains("hant", StringComparison.Ordinal)
                || norm.Contains("tw", StringComparison.Ordinal)
                || norm.Contains("hk", StringComparison.Ordinal)
                ? HudLanguage.ZhHant
                : HudLanguage.ZhHans;
        }
        return HudLanguage.En;
    }

    public static HudStrings For(HudLanguage language) => language switch
    {
        HudLanguage.ZhHans => ZhHans,
        HudLanguage.ZhHant => ZhHant,
        _ => En
    };

    public static HudStrings Current => For(DetectGameLanguage());

    private string Pick(string zhs, string zht, string en) => Language switch
    {
        HudLanguage.ZhHans => zhs,
        HudLanguage.ZhHant => zht,
        _ => en
    };

    // Header & chrome.
    public string Title => Pick("AI 助手", "AI 助手", "AI Copilot");
    public string HeaderDragTooltip => Pick(
        "按住拖动面板 · 双击回到右上角",
        "按住拖動面板 · 雙擊回到右上角",
        "Drag to move panel · Double-click to reset to top-right");
    public string OpacityTooltip => Pick(
        "切换透明度（鼠标悬停时自动变清晰）",
        "切換透明度（滑鼠懸停時自動變清晰）",
        "Cycle opacity (brightens automatically on hover)");
    public string CollapseTooltip => Pick(
        "折叠 / 展开面板 [F10]",
        "折疊 / 展開面板 [F10]",
        "Collapse / Expand HUD [F10]");

    // Modes.
    public string ModeShort(AiModMode mode) => mode switch
    {
        AiModMode.Off => Pick("暂停", "暫停", "OFF"),
        AiModMode.Advisor => Pick("军师", "軍師", "ADV"),
        AiModMode.AutoCombat => Pick("自动战", "自動戰", "CMBT"),
        AiModMode.AutoFullRun => Pick("全托管", "全託管", "FULL"),
        _ => "?"
    };

    public string ModeDisplay(AiModMode mode) => mode switch
    {
        AiModMode.Off => Pick("已暂停", "已暫停", "OFF"),
        AiModMode.Advisor => Pick("军师提示", "軍師提示", "ADVISOR"),
        AiModMode.AutoCombat => Pick("自动战斗", "自動戰鬥", "AUTO COMBAT"),
        AiModMode.AutoFullRun => Pick("全程托管", "全程託管", "AUTO FULL"),
        _ => "?"
    };

    public string ModeTooltip(AiModMode mode) => mode switch
    {
        AiModMode.Off => Pick("暂停 AI，完全由你操作 [F8]", "暫停 AI，完全由你操作 [F8]", "Pause AI completely [F8]"),
        AiModMode.Advisor => Pick("军师模式：只给推荐与角标，不自动操作 [F8]", "軍師模式：只給推薦與角標，不自動操作 [F8]", "Advisor: show move suggestions & card tags only [F8]"),
        AiModMode.AutoCombat => Pick("自动战斗：仅战斗自动打牌，其余由你决定 [F8]", "自動戰鬥：僅戰鬥自動打牌，其餘由你決定 [F8]", "Auto Combat: play fights automatically [F8]"),
        AiModMode.AutoFullRun => Pick("全程托管：战斗、选路、奖励、商店、事件全自动 [F8]", "全程託管：戰鬥、選路、獎勵、商店、事件全自動 [F8]", "Full Auto: play combat, map, rewards, shop & events [F8]"),
        _ => string.Empty
    };

    // Toolbar.
    public string StepButton => Pick("走一步 [F7]", "走一步 [F7]", "Step [F7]");
    public string StepTooltip => Pick("立即让 AI 执行当前最优的 1 步操作 [F7]", "立即讓 AI 執行當前最優的 1 步操作 [F7]", "Let the AI play the top move once right now [F7]");
    public string SpeedTooltip => Pick(
        "自动操作间隔：0.10s / 0.25s / 0.45s / 0.80s / 1.50s / 2.50s（左键下一档 · 右键上一档 · F9 切换）",
        "自動操作間隔：0.10s / 0.25s / 0.45s / 0.80s / 1.50s / 2.50s（左鍵下一檔 · 右鍵上一檔 · F9 切換）",
        "Auto-play interval: 0.10s / 0.25s / 0.45s / 0.80s / 1.50s / 2.50s (Left-click next · Right-click prev · F9)");
    public string GuardButton(bool enabled) => enabled
        ? Pick("防呆+", "防呆+", "Guard+")
        : Pick("防呆", "防呆", "Guard");
    public string GuardTooltip => Pick(
        "安全防呆开关：避免乱扔药水、优先领免费金币/遗物、防止卡循环、联机等队友先上 buff",
        "安全防呆開關：避免亂扔藥水、優先領免費金幣/遺物、防止卡循環、連線等隊友先上 buff",
        "Safety guard: avoids wasting potions, claims free gold/relics, prevents loops, yields to ally buffs in co-op");
    public string BadgesButton(bool enabled) => enabled
        ? Pick("角标+", "角標+", "Tags+")
        : Pick("角标", "角標", "Tags");
    public string BadgesTooltip => Pick(
        "开启或隐藏手牌、地图节点和按钮上的推荐百分比角标",
        "開啟或隱藏手牌、地圖節點和按鈕上的推薦百分比角標",
        "Show or hide floating percentage tags over cards, map nodes & buttons");

    // KPI & section titles.
    public string KpiWin => Pick("胜率", "勝率", "WIN %");
    public string KpiValue => Pick("局势分", "局勢分", "VALUE");
    public string KpiEstHp => Pick("预计血量", "預計血量", "EST.HP");
    public string KpiRemFloors => Pick("预计剩余", "預計剩餘", "+FLOORS");
    public string KpiFloor => Pick("楼层", "樓層", "FLOOR");
    public string KpiLatency => Pick("耗时", "耗時", "LATENCY");

    public string CompactWin(float winPct) => Pick(
        $"胜 {winPct * 100f:0}%",
        $"勝 {winPct * 100f:0}%",
        $"Win {winPct * 100f:0}%");

    public string FormatFloorShort(int floor) => Pick($"第 {floor} 层", $"第 {floor} 層", $"Fl {floor}");
    public string FormatRemFloors(float rem) => Pick($"+{rem:0.0}层", $"+{rem:0.0}層", $"+{rem:0.0}");
    public string FormatCoop(int players) => Pick($"联机 {players}人", $"連線 {players}人", $"Co-op {players}P");

    public string RecHeading => Pick("推荐操作", "推薦操作", "TOP MOVES");
    public string RecHint => Pick("点击即可执行", "點擊即可執行", "Click to play");
    public string RecRowTooltip(string label, float pct) => Pick(
        $"{label} ({pct:0.1}%) — 点击立即执行",
        $"{label} ({pct:0.1}%) — 點擊立即執行",
        $"{label} ({pct:0.1}%) — Click to play");

    public string FooterHint => Pick(
        "拖动标题移动 · 双击归位 · F7 走一步 · F8 模式 · F9 速度 · F10 折叠",
        "拖動標題移動 · 雙擊歸位 · F7 走一步 · F8 模式 · F9 速度 · F10 折疊",
        "Drag header · 2xClick reset · F7 Step · F8 Mode · F9 Spd · F10 Fold");

    // Status & banners.
    public string StatusPaused => Pick("已暂停（按 F8 切换模式 / F7 走一步）", "已暫停（按 F8 切換模式 / F7 走一步）", "Paused (F8 mode / F7 step)");
    public string StatusWaiting => Pick("等待下一步操作...", "等待下一步操作...", "Waiting for next decision...");
    public string StatusTransition => Pick("等待动画完成...", "等待動畫完成...", "Waiting for animation...");
    public string StatusRunFinished(RunOutcome outcome) => Pick(
        $"本局已结束（{FormatOutcome(outcome)}）",
        $"本局已結束（{FormatOutcome(outcome)}）",
        $"Run finished ({FormatOutcome(outcome)})");
    public string StatusAutoPaused(int count, string err) => Pick(
        $"已自动暂停（连续 {count} 次操作失败）：{err}",
        $"已自動暫停（連續 {count} 次操作失敗）：{err}",
        $"Auto-paused ({count} errors): {err}");
    public string StatusGuardActive(string reason) => Pick(
        $"防呆已介入：{FormatGuardReason(reason)}",
        $"防呆已介入：{FormatGuardReason(reason)}",
        $"Safety guard active: {reason}");
    public string StatusWaitingTeammate(string allyName, string actionLabel, float remainSec) => Pick(
        $"等队友先出：{allyName} · {actionLabel} ({remainSec:0.0}s) [F7 跳过]",
        $"等隊友先出：{allyName} · {actionLabel} ({remainSec:0.0}s) [F7 跳過]",
        $"Waiting for ally: {allyName} · {actionLabel} ({remainSec:0.0}s) [F7 skip]");

    public string ScreenName(ScreenKind kind) => kind switch
    {
        ScreenKind.Combat => Pick("战斗", "戰鬥", "Combat"),
        ScreenKind.Map => Pick("地图", "地圖", "Map"),
        ScreenKind.Event => Pick("事件", "事件", "Event"),
        ScreenKind.Shop => Pick("商店", "商店", "Shop"),
        ScreenKind.Reward => Pick("奖励", "獎勵", "Reward"),
        ScreenKind.RestSite => Pick("营火", "營火", "Rest"),
        ScreenKind.CardSelect => Pick("选牌", "選牌", "Card Select"),
        ScreenKind.GameOver => Pick("结算", "結算", "Finished"),
        _ => kind.ToString()
    };

    private string FormatOutcome(RunOutcome outcome) => outcome switch
    {
        RunOutcome.Victory => Pick("胜利", "勝利", "Victory"),
        RunOutcome.Defeat => Pick("失败", "失敗", "Defeat"),
        RunOutcome.Abandoned => Pick("已放弃", "已放棄", "Abandoned"),
        _ => outcome.ToString()
    };

    private string FormatGuardReason(string raw)
    {
        if (Language == HudLanguage.En || string.IsNullOrWhiteSpace(raw))
        {
            return raw;
        }
        return raw
            .Replace("keep-potion", Pick("保留药水", "保留藥水", "keep-potion"), StringComparison.Ordinal)
            .Replace("claim-free-reward", Pick("优先领免费奖励", "優先領免費獎勵", "claim-free-reward"), StringComparison.Ordinal)
            .Replace("cycle-ban", Pick("跳过重复循环", "跳過重複循環", "cycle-ban"), StringComparison.Ordinal);
    }

    // Action formatting.
    public string ActionEndTurn => Pick("结束回合", "結束回合", "End Turn");
    public string ActionConfirm => Pick("确认", "確認", "Confirm");
    public string ActionPlayCard(string card, string target) => string.IsNullOrEmpty(target)
        ? Pick($"打出 {card}", $"打出 {card}", $"Play {card}")
        : Pick($"打出 {card} -> {target}", $"打出 {card} -> {target}", $"Play {card} -> {target}");
    public string ActionUsePotion(string potion, string target) => string.IsNullOrEmpty(target)
        ? Pick($"使用 {potion}", $"使用 {potion}", $"Use {potion}")
        : Pick($"使用 {potion} -> {target}", $"使用 {potion} -> {target}", $"Use {potion} -> {target}");
    public string ActionDiscardPotion(string potion) => Pick($"丢弃 {potion}", $"丟棄 {potion}", $"Discard {potion}");
    public string FallbackCard(int slot) => Pick($"卡牌#{slot + 1}", $"卡牌#{slot + 1}", $"Card#{slot + 1}");
    public string FallbackPotion(int slot) => Pick($"药水#{slot + 1}", $"藥水#{slot + 1}", $"Potion#{slot + 1}");
    public string FallbackOption(int slot) => Pick($"选项#{slot + 1}", $"選項#{slot + 1}", $"Option#{slot + 1}");
    public string FallbackEnemy(int idx) => Pick($"敌人#{idx + 1}", $"敵人#{idx + 1}", $"Enemy#{idx + 1}");
    public string FallbackAlly(int idx) => Pick($"队友#{idx + 1}", $"隊友#{idx + 1}", $"Ally#{idx + 1}");
    public string AllyPrefix(string name) => Pick($"队友:{name}", $"隊友:{name}", $"Ally:{name}");
}
