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
    private void ProjectMapScreen(
        NMapScreen mapScreen,
        RunState runState,
        Player localPlayer,
        Dictionary<MapCoord, int> coordToCanonicalIndex,
        List<OptionBinding> options)
    {
        if (!mapScreen.IsTravelEnabled)
        {
            return;
        }

        List<NMapPoint> allPoints = UiTreeHelper.FindAll<NMapPoint>(mapScreen);
        var enabledPoints = allPoints
            .Where(mp => mp.IsVisibleInTree() && (mp.State == MapPointState.Travelable || mp.IsEnabled))
            .OrderBy(mp => mp.Point.coord.row)
            .ThenBy(mp => mp.Point.coord.col)
            .ToList();

        foreach (NMapPoint mapPoint in enabledPoints)
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!coordToCanonicalIndex.TryGetValue(mapPoint.Point.coord, out int canonicalIdx))
            {
                continue;
            }

            NMapPoint captured = mapPoint;
            NMapScreen capturedScreen = mapScreen;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.MapChoice,
                    EntityId = 0,
                    Enabled = 1,
                    Amount = canonicalIdx
                },
                Label = $"Map({captured.Point.coord.col},{captured.Point.coord.row}:{captured.Point.PointType})",
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    // Routes through VoteForMapCoordAction for both singleplayer & multiplayer co-op.
                    capturedScreen.OnMapPointSelectedLocally(captured);
                    return Task.CompletedTask;
                }
            });
        }
    }

    private void ProjectMerchantRoom(Player localPlayer, List<OptionBinding> options)
    {
        NMerchantRoom? room = NMerchantRoom.Instance;
        if (room == null || !GodotObject.IsInstanceValid(room))
        {
            return;
        }

        if (!room.Inventory.IsOpen)
        {
            room.OpenInventory();
        }

        bool hasPotionSlot = localPlayer.HasOpenPotionSlots;
        foreach (NMerchantSlot slot in room.Inventory.GetAllSlots())
        {
            if (options.Count >= ObservationLimits.MaxChoices - 1)
            {
                break;
            }
            MerchantEntry entry = slot.Entry;
            if (!entry.IsStocked)
            {
                continue;
            }

            OptionKind kind;
            ushort entityId = 0;
            byte upgradeLevel = 0;
            ushort enchantmentId = 0;
            string label = entry.GetType().Name;
            bool extraAllowed = true;

            if (entry is MerchantCardEntry cardEntry && cardEntry.CreationResult != null)
            {
                CardModel card = cardEntry.CreationResult.Card;
                kind = OptionKind.ShopCard;
                entityId = VocabId(card.Id);
                upgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue);
                enchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0;
                label = $"Buy {LocalizedTextHelper.FormatCard(card, card.Id.Entry)} ({entry.Cost}g)";
            }
            else if (entry is MerchantRelicEntry relicEntry && relicEntry.Model != null)
            {
                kind = OptionKind.ShopRelic;
                entityId = VocabId(relicEntry.Model.Id);
                label = $"Buy {LocalizedTextHelper.FormatRelic(relicEntry.Model, relicEntry.Model.Id.Entry)} ({entry.Cost}g)";
            }
            else if (entry is MerchantPotionEntry potionEntry && potionEntry.Model != null)
            {
                kind = OptionKind.ShopPotion;
                entityId = VocabId(potionEntry.Model.Id);
                label = $"Buy {LocalizedTextHelper.FormatPotion(potionEntry.Model, potionEntry.Model.Id.Entry)} ({entry.Cost}g)";
                extraAllowed = hasPotionSlot;
            }
            else if (entry is MerchantCardRemovalEntry)
            {
                kind = OptionKind.ShopCardRemoval;
                label = $"Remove Card ({entry.Cost}g)";
            }
            else
            {
                continue;
            }

            bool enabled = extraAllowed && entry.EnoughGold && entry.Id.HasValue;
            MerchantEntry capturedEntry = entry;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = kind,
                    EntityId = entityId,
                    UpgradeLevel = upgradeLevel,
                    Price = entry.Cost,
                    Enabled = enabled ? (byte)1 : (byte)0,
                    EnchantmentId = enchantmentId
                },
                Label = label,
                UiAnchor = slot,
                ExecuteAsync = async () =>
                {
                    // Synchronized purchase works identically in singleplayer and multiplayer co-op.
                    // Note: MerchantCardRemovalEntry (and relics like Astrolabe/Pandora-like effects)
                    // may open an overlay card-selection screen and await its completion, so do not
                    // deadlock waiting for purchaseTask once an overlay screen appears on NOverlayStack.
                    IOverlayScreen? overlayBefore = NOverlayStack.Instance?.Peek();
                    Task<bool> purchaseTask = RunManager.Instance.MerchantSynchronizer.PurchaseLocalEntry(capturedEntry);
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    while (!purchaseTask.IsCompleted && sw.Elapsed.TotalSeconds < 10.0)
                    {
                        IOverlayScreen? overlayNow = NOverlayStack.Instance?.Peek();
                        if (overlayNow != null && !ReferenceEquals(overlayNow, overlayBefore))
                        {
                            break;
                        }
                        await FullRunActionExecutor.NextProcessFramesAsync(1);
                    }
                    if (purchaseTask.IsCompleted)
                    {
                        await purchaseTask;
                    }
                }
            });
        }

        // Leave shop option.
        NMerchantRoom capturedRoom = room;
        options.Add(new OptionBinding
        {
            Token = new OptionToken
            {
                OptionKind = OptionKind.Leave,
                Enabled = 1
            },
            Label = "LeaveShop",
            UiAnchor = capturedRoom.ProceedButton,
            ExecuteAsync = async () =>
            {
                NBackButton? back = UiTreeHelper.FindFirst<NBackButton>(capturedRoom);
                if (back != null && back.IsVisibleInTree() && back.IsEnabled)
                {
                    back.ForceClick();
                    await FullRunActionExecutor.NextProcessFramesAsync(2);
                }
                if (capturedRoom.ProceedButton != null && capturedRoom.ProceedButton.IsEnabled)
                {
                    capturedRoom.ProceedButton.ForceClick();
                }
            }
        });
    }

    private void ProjectRestSiteRoom(List<OptionBinding> options)
    {
        Node? root = (Engine.GetMainLoop() as SceneTree)?.Root;
        NRestSiteRoom? room = root?.GetNodeOrNull<NRestSiteRoom>("/root/Game/RootSceneContainer/Run/RoomContainer/RestSiteRoom");
        if (room == null || !GodotObject.IsInstanceValid(room))
        {
            return;
        }

        // Once ProceedButton is visible & enabled, the rest-site action is already complete;
        // expose only Proceed so stale/animating rest buttons cannot be clicked twice.
        NProceedButton? proceed = room.ProceedButton;
        if (proceed != null && proceed.IsVisibleInTree() && proceed.IsEnabled)
        {
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Proceed,
                    Enabled = 1
                },
                Label = "ProceedRestSite",
                UiAnchor = proceed,
                ExecuteAsync = () =>
                {
                    proceed.ForceClick();
                    return Task.CompletedTask;
                }
            });
            return;
        }

        foreach (NRestSiteButton button in UiTreeHelper.FindAll<NRestSiteButton>(room))
        {
            if (options.Count >= ObservationLimits.MaxChoices - 1)
            {
                break;
            }
            if (!button.IsVisibleInTree())
            {
                continue;
            }

            string slug = StringHelper.Slugify(button.Option.GetType().Name);
            NRestSiteButton captured = button;
            bool enabled = captured.IsEnabled && captured.Option.IsEnabled;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.RestOption,
                    EntityId = _vocab.GetId($"REST_SITE_OPTION.{slug}"),
                    Enabled = enabled ? (byte)1 : (byte)0
                },
                Label = LocalizedTextHelper.FormatRestOption(captured.Option, captured.Option.GetType().Name),
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }
    }

    private void ProjectEventRoom(Player localPlayer, List<OptionBinding> options)
    {
        Node? root = (Engine.GetMainLoop() as SceneTree)?.Root;
        Node? eventRoom = root?.GetNodeOrNull("/root/Game/RootSceneContainer/Run/RoomContainer/EventRoom");
        if (eventRoom == null || !GodotObject.IsInstanceValid(eventRoom))
        {
            return;
        }

        foreach (NEventOptionButton button in UiTreeHelper.FindAll<NEventOptionButton>(eventRoom))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!button.IsVisibleInTree())
            {
                continue;
            }

            bool enabled = button.IsEnabled && !button.Option.IsLocked;
            OptionKind kind = button.Option.IsProceed ? OptionKind.Proceed : OptionKind.EventOption;
            ushort eventId = button.Event != null ? VocabId(button.Event.Id) : (ushort)0;
            ushort optionRelicId = button.Option.Relic != null ? VocabId(button.Option.Relic.Id) : (ushort)0;
            uint optionFlags = ComputeEventOptionFlags(button.Option, localPlayer);
            NEventOptionButton captured = button;

            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = kind,
                    EntityId = eventId,
                    Enabled = enabled ? (byte)1 : (byte)0,
                    Amount = options.Count,
                    EnchantmentId = optionRelicId,
                    OptionFlags = optionFlags
                },
                Label = LocalizedTextHelper.FormatEventOption(button.Option, $"EventOption[{options.Count}]"),
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }

        // Custom events such as FakeMerchant expose NProceedButton instead of NEventOptionButton.
        if (options.Count == 0)
        {
            NProceedButton? proceed = UiTreeHelper.FindFirst<NProceedButton>(eventRoom);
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
                    Label = "EventProceed",
                    UiAnchor = capturedProceed,
                    ExecuteAsync = () =>
                    {
                        capturedProceed.ForceClick();
                        return Task.CompletedTask;
                    }
                });
            }
        }
    }

    private void ProjectTreasureRoom(List<OptionBinding> options)
    {
        Node? root = (Engine.GetMainLoop() as SceneTree)?.Root;
        NTreasureRoom? room = root?.GetNodeOrNull<NTreasureRoom>("/root/Game/RootSceneContainer/Run/RoomContainer/TreasureRoom");
        if (room == null || !GodotObject.IsInstanceValid(room))
        {
            return;
        }

        var relicHolders = UiTreeHelper.FindAll<NTreasureRoomRelicHolder>(room)
            .Where(h => h.IsVisibleInTree() && h.IsEnabled)
            .ToList();

        foreach (NTreasureRoomRelicHolder holder in relicHolders)
        {
            if (options.Count >= ObservationLimits.MaxChoices - 1)
            {
                break;
            }
            RelicModel? relic = holder.Relic?.Model;
            ushort entityId = relic != null ? VocabId(relic.Id) : (ushort)0;
            NTreasureRoomRelicHolder captured = holder;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.RelicReward,
                    EntityId = entityId,
                    Enabled = 1
                },
                Label = LocalizedTextHelper.FormatRelic(relic, "TreasureRelic"),
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }

        if (relicHolders.Count == 0)
        {
            NClickableControl? chest = room.GetNodeOrNull<NClickableControl>("Chest");
            if (chest != null && chest.IsVisibleInTree() && chest.IsEnabled)
            {
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.Proceed,
                        Enabled = 1
                    },
                    Label = "OpenChest",
                    UiAnchor = chest,
                    ExecuteAsync = () =>
                    {
                        chest.ForceClick();
                        return Task.CompletedTask;
                    }
                });
            }
        }

        if (room.ProceedButton != null && room.ProceedButton.IsVisibleInTree() && room.ProceedButton.IsEnabled)
        {
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Proceed,
                    Enabled = 1
                },
                Label = "ProceedTreasure",
                UiAnchor = room.ProceedButton,
                ExecuteAsync = () =>
                {
                    room.ProceedButton.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }
    }

}
