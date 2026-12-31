#include "ColorMatch.h"

#include <cmath>

namespace srup_app
{
    namespace
    {
        class OnCard final : public PhotoLighter
        {
        public:
            OnCard(std::shared_ptr<SoftCard> card, srup_lighter* made) : m_card(std::move(card)), m_made(made, srup_lighter_destroy) {}
            srup_status Apply(float* rgb, int32_t w, int32_t h, int32_t x, int32_t y, int32_t fullWidth, int32_t fullHeight) const override
            {
                return m_card->Lighten(*m_made, rgb, w, h, x, y, fullWidth, fullHeight).status;
            }

            srup_lighter const* Made() const override { return m_made.get(); }

        private:
            std::shared_ptr<SoftCard> m_card;
            std::unique_ptr<srup_lighter, decltype(&srup_lighter_destroy)> m_made;
        };
    }

    EngineError MatchColors(std::shared_ptr<SoftCard> const& card, float const* rgb, float const* plain, float const* colored, int32_t w, int32_t h, std::vector<LaidPiece> const& pieces,
                            std::vector<PickedColor> const& picked, MaskEdge const& edge, LaidInOrder& laid, std::shared_ptr<PhotoLighter const>& lighter, std::string* said)
    {
        lighter = nullptr;
        std::vector<srup_match_layer> layers;
        for (LaidInOrder::Layer const& l : laid.layers) layers.push_back({sizeof(srup_match_layer), l.gray ? 1 : 0, l.mask.data(), edge.grow, edge.feather});
        std::vector<srup_match_piece> all;
        for (size_t i = 0; i < pieces.size(); ++i)
        {
            if (pieces[i].gray || laid.layer[i] < 0) continue;
            srup_match_piece p{};
            p.size = sizeof(p);
            p.layer = laid.layer[i];
            p.thing = laid.things[i].data();
            p.stroke = pieces[i].covers.data();
            p.a = picked[i].a, p.b = picked[i].b, p.light = picked[i].light, p.raise = picked[i].raise;
            all.push_back(p);
        }
        srup_lighter* made = nullptr;
        EngineError const e = card->Match(rgb, plain, colored ? colored : plain, w, h, layers, all, laid.planes, laid.mask, laid.gray, made);
        if (!e.Ok()) return e;
        if (made) lighter = std::make_shared<OnCard>(card, made);
        if (said)
            for (srup_match_piece const& p : all)
                *said += (said->empty() ? "" : "; ") + std::to_string(std::lround(p.answer)) + " answered, " + std::to_string(std::lround(p.moved)) + " moved";
        return e;
    }
}
