using System;
using Godot;

namespace Sts2AiAutoPlay;

/// <summary>A highlight that looks circled by hand with a brush: an ink edge, the colored stroke and a thin second pass.</summary>
internal sealed class InkFrame
{
    private static readonly Color Ink = new(0.10f, 0.065f, 0.035f, 0.95f);
    // Brush pressure along the stroke, as fractions of the full width.
    private static readonly Curve Pressure = CreatePressure();
    // Shared alpha-feathered 1D brush cross-section for true sub-pixel GPU antialiasing without viewport MSAA.
    private static ImageTexture? _strokeTexture;

    private readonly Line2D _edge = CreateLine();
    private readonly Line2D _paint = CreateLine();
    private readonly Line2D _sketch = CreateLine();
    private Vector2 _size;
    private Color _color;

    public Control Root { get; } = new() { MouseFilter = Control.MouseFilterEnum.Ignore };

    public InkFrame()
    {
        _edge.DefaultColor = Ink;
        Root.AddChild(_edge);
        Root.AddChild(_paint);
        Root.AddChild(_sketch);
    }

    public void Draw(Vector2 size, Color color)
    {
        if (size.X <= 0f || size.Y <= 0f)
        {
            return;
        }
        if (color != _color)
        {
            _color = color;
            _paint.DefaultColor = color;
            _sketch.DefaultColor = color.Lightened(0.45f);
        }
        // Redrawn only for a new size, so the stroke holds still while it follows its control.
        if (size.IsEqualApprox(_size))
        {
            return;
        }
        _size = size;
        Root.Size = size;
        float width = Math.Clamp(MathF.Min(size.X, size.Y) * 0.05f, 4f, 8f);
        // Widths are scaled slightly to compensate for the soft alpha-feathered edges of the stroke texture.
        _paint.Points = Trace(size, phase: 0f, turns: 1.14f);
        _paint.Width = width * 1.15f * 1.32f;
        _edge.Points = _paint.Points;
        _edge.Width = (width + 4f) * 1.15f * 1.28f;
        _sketch.Points = Trace(size, phase: 2.4f, turns: 0.62f);
        _sketch.Width = width * 0.45f * 1.35f;
    }

    // Walks a rounded rectangle from its top-left corner, a little more than once, drifting outwards and wobbling.
    private static Vector2[] Trace(Vector2 size, float phase, float turns)
    {
        float shortSide = MathF.Min(size.X, size.Y);
        float radius = MathF.Min(26f, shortSide * 0.3f);
        float wobble = Math.Clamp(shortSide * 0.028f, 1.8f, 6f);
        float total = 2f * (size.X - 2f * radius) + 2f * (size.Y - 2f * radius) + MathF.Tau * radius;
        int count = Math.Max(96, (int)(total * turns / 3.5f));
        var points = new Vector2[count + 1];
        for (int i = 0; i <= count; i++)
        {
            float s = (float)i / count;
            float t = s * turns;
            float offset = wobble * (0.6f * MathF.Sin(t * MathF.Tau * 2.6f + 1.3f + phase)
                + 0.4f * MathF.Sin(t * MathF.Tau * 5.3f + 4.1f + phase * 2f)
                + 2.2f * (s - 0.5f));
            (Vector2 point, Vector2 normal) = OnOutline(t * total - radius, size, radius);
            points[i] = point + normal * offset;
        }
        return points;
    }

    /// <summary>The point and outward normal at <paramref name="distance"/> clockwise along the rounded rectangle.</summary>
    private static (Vector2 Point, Vector2 Normal) OnOutline(float distance, Vector2 size, float radius)
    {
        float width = size.X - 2f * radius;
        float height = size.Y - 2f * radius;
        float arc = radius * MathF.PI / 2f;
        float total = 2f * (width + height) + 4f * arc;
        float d = (distance % total + total) % total;
        for (int side = 0; ; side++)
        {
            // Each side is a straight edge followed by the corner it leads into: top, right, bottom, left.
            float angle = (side - 1) * MathF.PI / 2f;
            Vector2 normal = Vector2.FromAngle(angle);
            Vector2 along = Vector2.FromAngle(angle + MathF.PI / 2f);
            float length = side % 2 == 0 ? width : height;
            Vector2 corner = side switch
            {
                0 => new Vector2(size.X - radius, radius),
                1 => new Vector2(size.X - radius, size.Y - radius),
                2 => new Vector2(radius, size.Y - radius),
                _ => new Vector2(radius, radius),
            };
            if (d <= length)
            {
                return (corner + normal * radius - along * (length - d), normal);
            }
            d -= length;
            if (d <= arc || side == 3)
            {
                Vector2 turned = Vector2.FromAngle(angle + d / radius);
                return (corner + turned * radius, turned);
            }
            d -= arc;
        }
    }

    private static Line2D CreateLine() => new()
    {
        WidthCurve = Pressure,
        JointMode = Line2D.LineJointMode.Round,
        BeginCapMode = Line2D.LineCapMode.Round,
        EndCapMode = Line2D.LineCapMode.Round,
        RoundPrecision = 12,
        Texture = GetStrokeTexture(),
        TextureMode = Line2D.LineTextureMode.Stretch,
        TextureFilter = CanvasItem.TextureFilterEnum.LinearWithMipmaps,
        // Disable Godot's wireframe-based Line2D AA, which leaves jagged edges on Vulkan/D3D12 without 2D MSAA.
        Antialiased = false
    };

    private static ImageTexture GetStrokeTexture()
    {
        if (_strokeTexture != null)
        {
            return _strokeTexture;
        }

        const int w = 4;
        const int h = 64;
        var img = Image.CreateEmpty(w, h, useMipmaps: true, Image.Format.Rgba8);
        for (int y = 0; y < h; y++)
        {
            float alpha;
            if (y == 0 || y == h - 1)
            {
                alpha = 0f;
            }
            else
            {
                float v = (y + 0.5f) / h;
                float dist = MathF.Abs(v - 0.5f) * 2f;
                float t = Math.Clamp((0.98f - dist) / (0.98f - 0.62f), 0f, 1f);
                alpha = t * t * (3f - 2f * t);
            }

            var pixel = new Color(1f, 1f, 1f, alpha);
            for (int x = 0; x < w; x++)
            {
                img.SetPixel(x, y, pixel);
            }
        }
        img.GenerateMipmaps();
        _strokeTexture = ImageTexture.CreateFromImage(img);
        return _strokeTexture;
    }

    private static Curve CreatePressure()
    {
        var curve = new Curve();
        curve.AddPoint(new Vector2(0f, 0.15f));
        curve.AddPoint(new Vector2(0.14f, 1f));
        curve.AddPoint(new Vector2(0.5f, 0.7f));
        curve.AddPoint(new Vector2(0.75f, 0.92f));
        curve.AddPoint(new Vector2(1f, 0.08f));
        return curve;
    }
}
