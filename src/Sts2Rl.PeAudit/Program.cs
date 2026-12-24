using System.Reflection;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;

// Steam Workshop rules 1-5: audits the PE metadata of every DLL in the given folder.
string[] bannedTypePrefixes =
[
    "System.IO.File",
    "System.IO.Directory",
    "System.IO.Path",
    "System.Diagnostics.Process",
    "System.Runtime.InteropServices.DllImport",
    "System.Runtime.InteropServices.NativeLibrary",
    "System.Reflection.Emit",
    "System.Security.Cryptography",
    "System.Net.",
    "System.Runtime.Loader",
];

if (args.Length != 1 || !Directory.Exists(args[0]))
{
    Console.Error.WriteLine("Usage: Sts2Rl.PeAudit <folder with DLLs>");
    return 2;
}

string[] dlls = Directory.GetFiles(args[0], "*.dll");
if (dlls.Length == 0)
{
    Console.Error.WriteLine($"No DLLs found in {args[0]}");
    return 2;
}

var violations = new List<string>();
foreach (string path in dlls)
{
    Audit(path);
}

foreach (string violation in violations)
{
    Console.Error.WriteLine(violation);
}
if (violations.Count > 0)
{
    return 1;
}
Console.WriteLine($"Workshop compliance self-audit PASSED for {dlls.Length} DLLs (0 native, 0 P/Invokes, 0 banned TypeRefs).");
return 0;

void Audit(string path)
{
    string file = Path.GetFileName(path);
    using var stream = File.OpenRead(path);
    using var pe = new PEReader(stream);
    if (!pe.HasMetadata)
    {
        violations.Add($"Native (non-.NET) DLL rejected by Workshop Rule 1: {file}");
        return;
    }

    MetadataReader reader = pe.GetMetadataReader();
    foreach (MethodDefinitionHandle handle in reader.MethodDefinitions)
    {
        MethodDefinition method = reader.GetMethodDefinition(handle);
        if ((method.Attributes & MethodAttributes.PinvokeImpl) != 0)
        {
            violations.Add($"P/Invoke method rejected by Workshop Rule 1 in {file}: {reader.GetString(method.Name)}");
        }
    }

    foreach (TypeReferenceHandle handle in reader.TypeReferences)
    {
        string type = FullName(reader, handle);
        if (bannedTypePrefixes.Any(prefix => type.StartsWith(prefix, StringComparison.Ordinal)))
        {
            violations.Add($"Disallowed API TypeRef '{type}' found in {file}");
        }
    }

    foreach (MemberReferenceHandle handle in reader.MemberReferences)
    {
        MemberReference member = reader.GetMemberReference(handle);
        if (member.Parent.Kind != HandleKind.TypeReference)
        {
            continue;
        }
        string type = FullName(reader, (TypeReferenceHandle)member.Parent);
        string name = reader.GetString(member.Name);
        if (type == "System.Reflection.Assembly" && name.StartsWith("Load", StringComparison.Ordinal))
        {
            violations.Add($"Runtime Assembly.Load* rejected by Workshop Rule 3 in {file}");
        }
        if (type == "System.Environment" && name != "get_CurrentManagedThreadId")
        {
            violations.Add($"Disallowed System.Environment.{name} call in {file}");
        }
    }
}

static string FullName(MetadataReader reader, TypeReferenceHandle handle)
{
    TypeReference type = reader.GetTypeReference(handle);
    string space = reader.GetString(type.Namespace);
    string name = reader.GetString(type.Name);
    return space.Length > 0 ? $"{space}.{name}" : name;
}
