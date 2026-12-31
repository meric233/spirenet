using System;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Encoding;

public sealed partial class ObsEncoder
{
    /// <summary>
    /// Training-only HDRAW trailer. CARDS already encodes each visible draw pile as either
    /// exact known rows or a canonical multiset; _cardRow maps every card instance to the
    /// representative row that contains it. Walking the live draw pile therefore preserves
    /// the hidden order without adding any card information to CARDS.
    /// </summary>
    private void EncodeHiddenDraw()
    {
        if (!_inCombat)
        {
            return;
        }
        for (int seat = 0; seat < _nSeats; seat++)
        {
            if (!Options.SeesPrivate(seat))
            {
                continue;
            }
            Player player = _run.Players[seat];
            PlayerCombatState? pcs = player.PlayerCombatState;
            if (pcs == null)
            {
                continue;
            }
            var draw = pcs.DrawPile.Cards;
            for (int pos = 0; pos < draw.Count; pos++)
            {
                CardModel card = draw[pos];
                if (!_cardRow.TryGetValue(card, out int ownerRow))
                {
                    throw new InvalidOperationException(
                        $"HDRAW: draw card {card.Id.Entry} at seat {seat} position {pos} has no CARDS row");
                }
                Span<int> row = _w.AddHdrawRow();
                row[HdrawC.Seat] = seat;
                row[HdrawC.Pos] = pos;
                row[HdrawC.OwnerRow] = ownerRow;
            }
        }
    }
}
