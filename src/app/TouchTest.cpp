#include "TouchTest.h"

#include <algorithm>
#include <cmath>

#include "Restore.h" // ParseJson

namespace srup_app
{
    namespace
    {
        double Number(JsonValue const& of, std::string_view key, double otherwise)
        {
            JsonValue const* const v = of.Find(key);
            return v && v->type == JsonValue::Type::Number ? v->number : otherwise;
        }
        bool Numbers(JsonValue const* v, size_t count, double* out)
        {
            if (!v || v->type != JsonValue::Type::Array || v->items.size() != count) return false;
            for (size_t i = 0; i < count; ++i)
                if (v->items[i].type != JsonValue::Type::Number) return false;
                else out[i] = v->items[i].number;
            return true;
        }
        int32_t Whole(double v) { return static_cast<int32_t>(std::lround(std::clamp(v, -1e9, 1e9))); }
        int32_t Slider(JsonValue const& of, std::string_view key) { return std::clamp(Whole(Number(of, key, 0)), -100, 100); }
    }

    bool ReadTouchTest(std::string_view json, PixelSize photo, TouchUp& out, std::string& error)
    {
        out = {};
        JsonValue root;
        auto const bad = [&](std::string what) {
            error = std::move(what);
            out = {};
            return false;
        };
        if (!ParseJson(json, root) || root.type != JsonValue::Type::Object) return bad("not a JSON object");
        JsonValue const* const levels = root.Find("auto_levels");
        out.tones = {levels && levels->boolean, Slider(root, "brightness"), Slider(root, "contrast"), Slider(root, "highlights"),
                     Slider(root, "shadows"),   Slider(root, "warmth"),     Slider(root, "tint"),     Slider(root, "saturation"),
                     Slider(root, "vibrance")};
        JsonValue const* const actions = root.Find("actions");
        if (actions && actions->type != JsonValue::Type::Array) return bad("actions is not a list");
        for (size_t i = 0; actions && i < actions->items.size(); ++i)
        {
            JsonValue const& v = actions->items[i];
            std::string const where = "action " + std::to_string(i + 1) + ": ";
            JsonValue const* const tool = v.Find("tool");
            std::string const name = tool ? tool->string : std::string();
            TouchAction a;
            if (name == "brush") a.tool = TouchTool::Brush;
            else if (name == "eraser") a.tool = TouchTool::Eraser;
            else if (name == "dodge") a.tool = TouchTool::Dodge;
            else if (name == "burn") a.tool = TouchTool::Burn;
            else if (name == "fill") a.tool = TouchTool::Fill;
            else if (name == "redraw") a.tool = TouchTool::Redraw;
            else return bad(where + "no such tool");
            a.a = static_cast<int16_t>(std::clamp(Whole(Number(v, "a", 0) * 100), -12800, 12800));
            a.b = static_cast<int16_t>(std::clamp(Whole(Number(v, "b", 0) * 100), -12800, 12800));
            a.strength = static_cast<uint8_t>(std::clamp(Whole(Number(v, "strength", 100)), 0, 100));
            a.feather = static_cast<uint8_t>(std::clamp(Whole(Number(v, "feather", 50)), 0, 100));
            a.method = static_cast<RedrawMethod>(std::clamp(Whole(Number(v, "method", 1)), 1, 3));
            a.radius = Whole(Number(v, "radius", 0.02) * std::max(photo.w, photo.h) * 64);
            auto const at = [&](double const* p) { return TouchPoint{Whole(p[0] * photo.w * 4), Whole(p[1] * photo.h * 4)}; };
            auto points = std::make_shared<std::vector<TouchPoint>>();
            if (a.tool == TouchTool::Fill)
            {
                double e[4];
                if (!Numbers(v.Find("ellipse"), 4, e) || !(e[2] > 0) || !(e[3] > 0)) return bad(where + "no ellipse");
                points->push_back(at(e));
                auto map = std::make_shared<FillMap>();
                for (int32_t y = 0; y < kFillSide; ++y)
                    for (int32_t x = 0; x < kFillSide; ++x)
                    {
                        int32_t in = 0; // of 7 points in the cell
                        for (int32_t k = 0; k < 7; ++k)
                        {
                            double const dx = ((x + (k + 0.5) / 7) / kFillSide - e[0]) / e[2], dy = ((y + (k * 3 % 7 + 0.5) / 7) / kFillSide - e[1]) / e[3];
                            in += dx * dx + dy * dy <= 1;
                        }
                        (*map)[static_cast<size_t>(y) * kFillSide + x] = static_cast<uint8_t>(in);
                    }
                a.map = std::move(map);
            }
            else
            {
                JsonValue const* const list = v.Find("points");
                for (size_t k = 0; list && k < list->items.size(); ++k)
                {
                    double p[2];
                    if (!Numbers(&list->items[k], 2, p)) return bad(where + "a point is two numbers");
                    points->push_back(at(p));
                }
                if (points->empty()) return bad(where + "no points");
            }
            a.points = std::move(points);
            a.group = GroupFor(out.actions, a);
            out.actions.push_back(MakeAction(std::move(a)));
        }
        if (!FitsRecord(out.actions)) return bad("too many actions");
        return true;
    }
}
