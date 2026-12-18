using System.Collections.Generic;
using Godot;

namespace Sts2Rl.GameCore;

public static class UiTreeHelper
{
    public static List<T> FindAll<T>(Node? start) where T : Node
    {
        var list = new List<T>();
        if (start != null && GodotObject.IsInstanceValid(start))
        {
            FindAllRecursive(start, list);
        }
        return list;
    }

    private static void FindAllRecursive<T>(Node node, List<T> found) where T : Node
    {
        if (!GodotObject.IsInstanceValid(node))
        {
            return;
        }
        if (node is T item)
        {
            found.Add(item);
        }
        foreach (Node child in node.GetChildren())
        {
            FindAllRecursive(child, found);
        }
    }

    public static T? FindFirst<T>(Node? start) where T : Node
    {
        if (start == null || !GodotObject.IsInstanceValid(start))
        {
            return null;
        }
        if (start is T result)
        {
            return result;
        }
        foreach (Node child in start.GetChildren())
        {
            T? found = FindFirst<T>(child);
            if (found != null)
            {
                return found;
            }
        }
        return null;
    }
}
