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
    private ushort ResolveCardSelectOverlayContext(IOverlayScreen overlay)
    {
        return overlay switch
        {
            NDeckUpgradeSelectScreen => _vocab.GetId("CARD_SELECT_CONTEXT.TO_UPGRADE"),
            NDeckTransformSelectScreen => _vocab.GetId("CARD_SELECT_CONTEXT.TO_TRANSFORM"),
            NDeckEnchantSelectScreen => _vocab.GetId("CARD_SELECT_CONTEXT.TO_ENCHANT"),
            NDeckCardSelectScreen => _vocab.GetId("CARD_SELECT_CONTEXT.FROM_DECK"),
            _ => _vocab.GetId("CARD_SELECT_CONTEXT.GENERIC")
        };
    }

    private void ProjectCardSelectOverlay(
        Node screen,
        List<OptionBinding> options,
        ref byte selectMin,
        ref byte selectMax,
        ref byte selectedCount,
        ref Func<Task>? confirmActionAsync)
    {
        // Detect any visible preview container across upgrade / transform / enchant / deck-select overlays.
        Control? visiblePreview = null;
        foreach (string previewPath in new[]
        {
            "%PreviewContainer",
            "%UpgradeSinglePreviewContainer",
            "%UpgradeMultiPreviewContainer",
            "%EnchantSinglePreviewContainer",
            "%EnchantMultiPreviewContainer",
        })
        {
            Control? candidate = screen.GetNodeOrNull<Control>(previewPath);
            if (candidate != null && GodotObject.IsInstanceValid(candidate) && candidate.Visible)
            {
                visiblePreview = candidate;
                break;
            }
        }

        NConfirmButton? activeConfirm = null;
        if (visiblePreview != null)
        {
            NConfirmButton? previewConfirm =
                visiblePreview.GetNodeOrNull<NConfirmButton>("%PreviewConfirm")
                ?? visiblePreview.GetNodeOrNull<NConfirmButton>("Confirm")
                ?? UiTreeHelper.FindAll<NConfirmButton>(visiblePreview)
                    .FirstOrDefault(b => b.IsVisibleInTree() && b.IsEnabled);
            if (previewConfirm != null && previewConfirm.IsEnabled)
            {
                activeConfirm = previewConfirm;
            }
        }
        else
        {
            NConfirmButton? mainConfirm =
                screen.GetNodeOrNull<NConfirmButton>("%Confirm")
                ?? screen.GetNodeOrNull<NConfirmButton>("Confirm")
                ?? UiTreeHelper.FindAll<NConfirmButton>(screen)
                    .FirstOrDefault(b => b.IsVisibleInTree() && b.IsEnabled);
            if (mainConfirm != null && mainConfirm.IsEnabled)
            {
                activeConfirm = mainConfirm;
            }
        }

        HashSet<CardModel>? selectedCards = null;
        int prefsMinSelect = 0;
        int prefsMaxSelect = 0;
        if (screen is NCardGridSelectionScreen)
        {
            Type screenType = screen.GetType();
            FieldInfo? selField = SelectedCardsFields.GetOrAdd(
                screenType,
                t => t.GetField("_selectedCards", NonPublicInstance));
            if (selField?.GetValue(screen) is HashSet<CardModel> set)
            {
                selectedCards = set;
            }
            FieldInfo? prefsField = PrefsFields.GetOrAdd(
                screenType,
                t => t.GetField("_prefs", NonPublicInstance));
            if (prefsField?.GetValue(screen) is CardSelectorPrefs prefs)
            {
                prefsMinSelect = prefs.MinSelect;
                prefsMaxSelect = prefs.MaxSelect;
            }
        }

        selectedCount = (byte)Math.Clamp(selectedCards?.Count ?? 0, 0, byte.MaxValue);
        selectMax = (byte)Math.Clamp(prefsMaxSelect, 0, byte.MaxValue);

        // Keep SelectMin / SelectedCount strictly aligned with ActionSpace.BuildActionMask:
        // mask[0] (Confirm) is enabled iff SelectedCount >= SelectMin.
        if (activeConfirm != null)
        {
            selectMin = (byte)Math.Clamp(Math.Min(prefsMinSelect, selectedCount), 0, byte.MaxValue);
            NConfirmButton capturedConfirm = activeConfirm;
            confirmActionAsync = () =>
            {
                capturedConfirm.ForceClick();
                return Task.CompletedTask;
            };
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Confirm,
                    Enabled = 1
                },
                Label = "Confirm",
                UiAnchor = capturedConfirm,
                ExecuteAsync = confirmActionAsync
            });
        }
        else
        {
            selectMin = (byte)Math.Clamp(Math.Max(selectedCount + 1, prefsMinSelect), 1, byte.MaxValue);
        }

        // If preview container is open, user must confirm (do not click grid cards behind preview).
        if (visiblePreview != null)
        {
            selectMax = 0;
            return;
        }

        // Bundle selection screen exposes NCardBundle hitboxes instead of individual grid holders.
        if (screen is NChooseABundleSelectionScreen)
        {
            foreach (NCardBundle bundle in UiTreeHelper.FindAll<NCardBundle>(screen))
            {
                if (options.Count >= ObservationLimits.MaxChoices)
                {
                    break;
                }
                if (!bundle.IsVisibleInTree() || bundle.Hitbox == null)
                {
                    continue;
                }

                NCardBundle capturedBundle = bundle;
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.CardSelectChoice,
                        Enabled = 1
                    },
                    Label = "CardBundle",
                    UiAnchor = capturedBundle.Hitbox,
                    ExecuteAsync = () =>
                    {
                        capturedBundle.Hitbox.ForceClick();
                        return Task.CompletedTask;
                    }
                });
            }
            return;
        }

        bool selectionCapReached = activeConfirm != null && prefsMaxSelect > 0 && selectedCount >= prefsMaxSelect;
        NCardGrid? grid = UiTreeHelper.FindFirst<NCardGrid>(screen);
        if (screen is NCardGridSelectionScreen gridScreen && grid != null && grid.SortedCards.Count > 0)
        {
            IReadOnlyList<CardModel> sortedCards = grid.SortedCards;
            for (int cardIndex = 0; cardIndex < sortedCards.Count; cardIndex++)
            {
                if (options.Count >= ObservationLimits.MaxChoices)
                {
                    break;
                }

                CardModel card = sortedCards[cardIndex];
                if (card == null)
                {
                    continue;
                }

                // Disable cards already in _selectedCards so the agent cannot toggle-loop A<->B
                // on multi-card grid selections (e.g. NSimpleCardSelectScreen / NDeckCardSelectScreen).
                bool alreadySelected = selectedCards != null && selectedCards.Contains(card);
                bool cardEnabled = !alreadySelected && !selectionCapReached;
                NGridCardHolder? visibleHolder = grid.GetCardHolder(card);
                Control? uiAnchor = visibleHolder != null
                    && GodotObject.IsInstanceValid(visibleHolder)
                    && visibleHolder.IsVisibleInTree()
                    ? visibleHolder
                    : null;

                CardModel capturedCard = card;
                int capturedIndex = cardIndex;
                NCardGrid capturedGrid = grid;
                NCardGridSelectionScreen capturedScreen = gridScreen;
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.CardSelectChoice,
                        EntityId = VocabId(card.Id),
                        UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                        Enabled = cardEnabled ? (byte)1 : (byte)0,
                        EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0
                    },
                    Label = LocalizedTextHelper.FormatCard(card, card.Id.Entry),
                    UiAnchor = uiAnchor,
                    ExecuteAsync = () => SelectCardFromGridAsync(capturedScreen, capturedGrid, capturedCard, capturedIndex)
                });
            }
        }
        else
        {
            List<NCardHolder> holders = UiTreeHelper.FindAll<NCardHolder>(screen);
            foreach (NCardHolder holder in holders)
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
                bool alreadySelected = selectedCards != null && selectedCards.Contains(card);
                bool cardEnabled = !alreadySelected && !selectionCapReached;
                NCardHolder captured = holder;
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.CardSelectChoice,
                        EntityId = VocabId(card.Id),
                        UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                        Enabled = cardEnabled ? (byte)1 : (byte)0,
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
        }

        // Expose optional SkipButton on NChooseACardSelectionScreen when skippable.
        if (screen is NChooseACardSelectionScreen && options.Count < ObservationLimits.MaxChoices)
        {
            NClickableControl? skipBtn = screen.GetNodeOrNull<NClickableControl>("SkipButton");
            if (skipBtn != null && skipBtn.IsVisibleInTree() && skipBtn.IsEnabled)
            {
                NClickableControl capturedSkip = skipBtn;
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.Skip,
                        Enabled = 1
                    },
                    Label = "SkipCardSelect",
                    UiAnchor = capturedSkip,
                    ExecuteAsync = () =>
                    {
                        capturedSkip.ForceClick();
                        return Task.CompletedTask;
                    }
                });
            }
        }
    }

    private void ProjectHandSelection(
        NPlayerHand hand,
        List<OptionBinding> options,
        ref byte selectMin,
        ref byte selectMax,
        ref byte selectedCount,
        ref Func<Task>? confirmActionAsync)
    {
        int currentSelected = 0;
        if (HandSelectedCardsField?.GetValue(hand) is List<CardModel> handSelected)
        {
            currentSelected = handSelected.Count;
        }
        int prefsMinSelect = 0;
        int prefsMaxSelect = 0;
        if (HandPrefsField?.GetValue(hand) is CardSelectorPrefs handPrefs)
        {
            prefsMinSelect = handPrefs.MinSelect;
            prefsMaxSelect = handPrefs.MaxSelect;
        }

        selectedCount = (byte)Math.Clamp(currentSelected, 0, byte.MaxValue);
        selectMax = (byte)Math.Clamp(prefsMaxSelect, 0, byte.MaxValue);

        NConfirmButton? confirm = UiTreeHelper.FindAll<NConfirmButton>(hand)
            .FirstOrDefault(b => b.IsVisibleInTree() && b.IsEnabled);

        // When MaxSelect cards are already selected and Confirm is enabled (e.g. Armaments, True Grit),
        // clicking another hand card swaps the selected card back into hand causing an A<->B loop;
        // disable further card clicks so the agent confirms cleanly.
        bool selectionCapReached = confirm != null && prefsMaxSelect > 0 && currentSelected >= prefsMaxSelect;

        foreach (NHandCardHolder holder in hand.ActiveHolders)
        {
            if (options.Count >= ObservationLimits.MaxChoices - 1)
            {
                break;
            }
            if (holder.CardModel == null)
            {
                continue;
            }

            CardModel card = holder.CardModel;
            NHandCardHolder captured = holder;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.CardSelectChoice,
                    EntityId = VocabId(card.Id),
                    UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                    Enabled = selectionCapReached ? (byte)0 : (byte)1,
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

        if (confirm != null)
        {
            selectMin = (byte)Math.Clamp(Math.Min(prefsMinSelect, selectedCount), 0, byte.MaxValue);
            NConfirmButton capturedConfirm = confirm;
            confirmActionAsync = () =>
            {
                capturedConfirm.ForceClick();
                return Task.CompletedTask;
            };
            if (options.Count < ObservationLimits.MaxChoices)
            {
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.Confirm,
                        Enabled = 1
                    },
                    Label = "ConfirmHandSelect",
                    UiAnchor = capturedConfirm,
                    ExecuteAsync = confirmActionAsync
                });
            }
        }
        else
        {
            selectMin = (byte)Math.Clamp(Math.Max(selectedCount + 1, prefsMinSelect), 1, byte.MaxValue);
        }
    }


    private static async Task SelectCardFromGridAsync(
        NCardGridSelectionScreen gridScreen,
        NCardGrid grid,
        CardModel card,
        int cardIndex)
    {
        if (!GodotObject.IsInstanceValid(gridScreen) || !GodotObject.IsInstanceValid(grid))
        {
            throw new InvalidOperationException("Card grid selection screen is no longer valid.");
        }

        // 1. Fast path: holder is already materialized in the visible viewport.
        NGridCardHolder? holder = grid.GetCardHolder(card);
        if (holder != null && GodotObject.IsInstanceValid(holder))
        {
            grid.EmitSignal(NCardGrid.SignalName.HolderPressed, holder);
            return;
        }

        // 2. Virtualized offscreen card: scroll grid toward the card's row and reallocate holders
        // so player-mode visuals scroll smoothly to the selected card.
        try
        {
            int columns = GridColumnsProperty?.GetValue(grid) is int c && c > 0 ? c : 5;
            Vector2 cardSize = GridCardSizeField?.GetValue(grid) is Vector2 sz && sz.Y > 1f
                ? sz
                : new Vector2(240f, 336f);
            float scrollTop = GridScrollLimitTopProperty?.GetValue(grid) is float top ? top : 0f;
            float scrollBottom = GridScrollLimitBottomProperty?.GetValue(grid) is float bot ? bot : scrollTop;

            int row = Math.Max(0, cardIndex / columns);
            float rowHeight = cardSize.Y + 40f;
            float desiredY = -(row * rowHeight);
            float minScroll = MathF.Min(scrollTop, scrollBottom);
            float maxScroll = MathF.Max(scrollTop, scrollBottom);
            float clampedY = Math.Clamp(desiredY, minScroll, maxScroll);

            grid.SetScrollPosition(clampedY);
            GridAllocateHoldersMethod?.Invoke(grid, null);
            await FullRunActionExecutor.NextProcessFramesAsync(1);
            GridAllocateHoldersMethod?.Invoke(grid, null);

            holder = grid.GetCardHolder(card);
            if (holder != null && GodotObject.IsInstanceValid(holder))
            {
                grid.EmitSignal(NCardGrid.SignalName.HolderPressed, holder);
                return;
            }
        }
        catch
        {
            // Fall through to direct OnCardClicked dispatch below.
        }

        // 3. Guaranteed offscreen fallback: invoke the exact NCardGridSelectionScreen.OnCardClicked(CardModel)
        // handler that NCardGrid.HolderPressed is wired to (all 6 subclasses operate directly on CardModel).
        if (GridScreenOnCardClickedMethod != null)
        {
            GridScreenOnCardClickedMethod.Invoke(gridScreen, new object[] { card });
            return;
        }

        throw new InvalidOperationException(
            $"Card '{card.Id.Entry}' at grid index {cardIndex} is offscreen and OnCardClicked is unavailable.");
    }

}
