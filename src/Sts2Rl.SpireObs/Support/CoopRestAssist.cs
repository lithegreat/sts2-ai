using System;
using System.Linq;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Game;
using SpireHost.Driver;

namespace SpireAdvisor;

/// <summary>
/// Co-op rest-site extension for upstream Game/Assist.cs: handles MendRestSiteOption teammate targeting.
/// </summary>
internal static class CoopRestAssist
{
    public static async Task<bool> RestAsync(LegalAction a, Func<LegalAction, bool> clickRest)
    {
        if (!clickRest(a))
        {
            return false;
        }
        if (a.Source.RestOption is not MendRestSiteOption)
        {
            return true;
        }

        // Mend opens NTargetManager to pick a teammate; resolve target seat from Aux and confirm cleanly through it.
        NRestSiteRoom? rest = NRun.Instance?.RestSiteRoom;
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (rest == null || !GodotObject.IsInstanceValid(rest) || run == null || a.Aux < 0 || a.Aux >= run.Players.Count)
        {
            return false;
        }
        Player target = run.Players[a.Aux];
        NTargetManager? tm = null;
        for (int wait = 0; wait < 30; wait++)
        {
            tm = NTargetManager.Instance;
            if (tm != null && GodotObject.IsInstanceValid(tm) && tm.IsInSelection)
            {
                break;
            }
            if (!GodotObject.IsInstanceValid(rest))
            {
                return false;
            }
            await Assist.Frames(1);
        }
        if (tm == null || !GodotObject.IsInstanceValid(tm) || !tm.IsInSelection)
        {
            return false;
        }
        NRestSiteCharacter? targetChar = rest.GetCharacterForPlayer(target)
            ?? rest.characterAnims.FirstOrDefault(c => GodotObject.IsInstanceValid(c) && c.Player == target);
        if (targetChar == null || !GodotObject.IsInstanceValid(targetChar) || !tm.AllowedToTargetNode(targetChar))
        {
            tm.CancelTargeting();
            return false;
        }
        tm.OnNodeHovered(targetChar);
        tm.FinishTargeting(cancel: false);
        return true;
    }
}
