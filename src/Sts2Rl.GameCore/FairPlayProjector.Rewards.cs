using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Relics;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Vocab;


/// <summary>
using Sts2Rl.SharedProjection;

namespace Sts2Rl.GameCore;

public sealed partial class FairPlayProjector
{
    private void ProjectRewardsScreen(NRewardsScreen screen, Player localPlayer, List<OptionBinding> options)
    {
        bool hasPotionSlot = localPlayer.HasOpenPotionSlots;
        List<Control>? skippedButtons = RewardsSkippedButtonsField?.GetValue(screen) as List<Control>;
        foreach (NRewardButton button in UiTreeHelper.FindAll<NRewardButton>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!button.IsVisibleInTree())
            {
                continue;
            }

            Reward? reward = button.Reward;
            OptionKind kind = OptionKind.Proceed;
            ushort entityId = 0;
            int amount = 0;
            // Once the agent opens a CardReward and explicitly skips it, disable reopening that same
            // skipped button so stochastic exploration never bounces CardReward <-> Skip into a stall.
            bool alreadySkipped = skippedButtons != null && skippedButtons.Contains(button);
            bool enabled = button.IsEnabled && !alreadySkipped;
            string label = reward?.GetType().Name ?? "Reward";

            if (reward is CardReward)
            {
                kind = OptionKind.CardReward;
                label = "CardReward";
            }
            else if (reward is RelicReward relicReward)
            {
                kind = OptionKind.RelicReward;
                entityId = relicReward.Relic != null ? VocabId(relicReward.Relic.Id) : (ushort)0;
                label = LocalizedTextHelper.FormatRelic(relicReward.Relic, "RelicReward");
            }
            else if (reward is PotionReward potionReward)
            {
                kind = OptionKind.PotionReward;
                entityId = potionReward.Potion != null ? VocabId(potionReward.Potion.Id) : (ushort)0;
                enabled = enabled && hasPotionSlot;
                label = LocalizedTextHelper.FormatPotion(potionReward.Potion, "PotionReward");
            }
            else if (reward is GoldReward goldReward)
            {
                kind = OptionKind.GoldReward;
                amount = goldReward.Amount;
                label = $"Gold({amount})";
            }

            NRewardButton captured = button;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = kind,
                    EntityId = entityId,
                    Enabled = enabled ? (byte)1 : (byte)0,
                    Amount = amount
                },
                Label = label,
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }

        NProceedButton? proceed = UiTreeHelper.FindFirst<NProceedButton>(screen);
        if (proceed != null && options.Count < ObservationLimits.MaxChoices && proceed.IsVisibleInTree())
        {
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Proceed,
                    Enabled = proceed.IsEnabled ? (byte)1 : (byte)0
                },
                Label = "Proceed",
                UiAnchor = proceed,
                ExecuteAsync = () =>
                {
                    proceed.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }
    }

    private void ProjectCardRewardScreen(NCardRewardSelectionScreen screen, List<OptionBinding> options)
    {
        foreach (NCardHolder holder in UiTreeHelper.FindAll<NCardHolder>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!holder.IsVisibleInTree() || holder.CardModel == null)
            {
                continue;
            }

            CardModel card = holder.CardModel;
            NCardHolder captured = holder;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.CardReward,
                    EntityId = VocabId(card.Id),
                    UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                    Enabled = 1,
                    EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0
                },
                Label = LocalizedTextHelper.FormatCard(card, card.Id.Entry),
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.EmitSignal(NCardHolder.SignalName.Pressed, captured);
                    return Task.CompletedTask;
                }
            });
        }

        foreach (NClickableControl alt in UiTreeHelper.FindAll<NClickableControl>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!alt.IsVisibleInTree() || !alt.IsEnabled)
            {
                continue;
            }
            string typeName = alt.GetType().Name;
            if (!typeName.Contains("Skip", StringComparison.OrdinalIgnoreCase) &&
                !typeName.Contains("Alternative", StringComparison.OrdinalIgnoreCase) &&
                !typeName.Contains("Back", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            NClickableControl captured = alt;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Skip,
                    Enabled = 1
                },
                Label = typeName,
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }
    }

    private void ProjectCrystalSphereScreen(NCrystalSphereScreen screen, List<OptionBinding> options)
    {
        NProceedButton? proceed = screen.GetNodeOrNull<NProceedButton>("%ProceedButton")
            ?? UiTreeHelper.FindFirst<NProceedButton>(screen);
        if (proceed != null && proceed.IsVisibleInTree() && proceed.IsEnabled)
        {
            NProceedButton capturedProceed = proceed;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Proceed,
                    Enabled = 1
                },
                Label = "CrystalSphereProceed",
                UiAnchor = capturedProceed,
                ExecuteAsync = () =>
                {
                    capturedProceed.ForceClick();
                    return Task.CompletedTask;
                }
            });
            return;
        }

        // Do not expose hidden cells once DivinationCount reaches 0 while finishing animation runs.
        if (CrystalSphereEntityField?.GetValue(screen) is CrystalSphereMinigame minigame && minigame.DivinationCount <= 0)
        {
            return;
        }

        int idx = 0;
        foreach (NCrystalSphereCell cell in UiTreeHelper.FindAll<NCrystalSphereCell>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!cell.IsVisibleInTree() || !cell.IsEnabled || !cell.Entity.IsHidden)
            {
                continue;
            }
            NCrystalSphereCell captured = cell;
            int cellIdx = idx++;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.EventOption,
                    EntityId = _vocab.GetId("EVENT.CRYSTAL_SPHERE"),
                    Enabled = 1,
                    Amount = cellIdx
                },
                Label = $"CrystalCell[{cellIdx}]",
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }
    }

    private void ProjectRelicSelectionScreen(NChooseARelicSelection screen, List<OptionBinding> options)
    {
        var seenControls = new HashSet<NClickableControl>();

        foreach (NRelicBasicHolder holder in UiTreeHelper.FindAll<NRelicBasicHolder>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!holder.IsVisibleInTree() || !holder.IsEnabled)
            {
                continue;
            }

            seenControls.Add(holder);
            RelicModel? relic = holder.Relic?.Model;
            ushort entityId = relic != null ? VocabId(relic.Id) : (ushort)0;
            NRelicBasicHolder captured = holder;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.RelicReward,
                    EntityId = entityId,
                    Enabled = 1
                },
                Label = LocalizedTextHelper.FormatRelic(relic, captured.Name.ToString()),
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }

        foreach (NChoiceSelectionSkipButton skipBtn in UiTreeHelper.FindAll<NChoiceSelectionSkipButton>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!skipBtn.IsVisibleInTree() || !skipBtn.IsEnabled || !seenControls.Add(skipBtn))
            {
                continue;
            }

            NChoiceSelectionSkipButton capturedSkip = skipBtn;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Skip,
                    Enabled = 1
                },
                Label = "SkipRelic",
                UiAnchor = capturedSkip,
                ExecuteAsync = () =>
                {
                    capturedSkip.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }

        // Defensive fallback if a future or custom relic selection screen uses other clickable controls.
        if (options.Count == 0)
        {
            foreach (NClickableControl button in UiTreeHelper.FindAll<NClickableControl>(screen))
            {
                if (options.Count >= ObservationLimits.MaxChoices)
                {
                    break;
                }
                if (!button.IsVisibleInTree() || !button.IsEnabled || !seenControls.Add(button))
                {
                    continue;
                }

                string name = button.Name.ToString();
                bool isSkip = name.Contains("Skip", StringComparison.OrdinalIgnoreCase)
                    || button.GetType().Name.Contains("Skip", StringComparison.OrdinalIgnoreCase);
                NClickableControl captured = button;
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = isSkip ? OptionKind.Skip : OptionKind.RelicReward,
                        Enabled = 1
                    },
                    Label = isSkip ? "SkipRelic" : name,
                    UiAnchor = captured,
                    ExecuteAsync = () =>
                    {
                        captured.ForceClick();
                        return Task.CompletedTask;
                    }
                });
            }
        }
    }

}
