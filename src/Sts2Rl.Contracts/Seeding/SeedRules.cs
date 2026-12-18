namespace Sts2Rl.Contracts.Seeding;

public enum SeedDomain
{
    Training = 0,
    Evaluation = 1
}

public static class SeedRules
{
    public const uint DomainBit = 1u << 31;
    public const uint MaxSeedIndex = DomainBit - 1;

    public static uint Create(SeedDomain domain, uint index)
    {
        if (domain != SeedDomain.Training && domain != SeedDomain.Evaluation)
        {
            throw new ArgumentOutOfRangeException(nameof(domain));
        }

        if (index > MaxSeedIndex)
        {
            throw new ArgumentOutOfRangeException(nameof(index), "Seed index must fit in 31 bits.");
        }

        return (domain == SeedDomain.Evaluation ? DomainBit : 0u) | index;
    }

    public static SeedDomain DomainOf(uint seed)
    {
        return (seed & DomainBit) != 0 ? SeedDomain.Evaluation : SeedDomain.Training;
    }

    public static bool IsInDomain(uint seed, SeedDomain domain)
    {
        return DomainOf(seed) == domain;
    }

    public static IEnumerable<uint> TrainingSeeds(uint start, int count)
    {
        ValidateRange(start, count);
        for (var i = 0; i < count; i++)
        {
            yield return Create(SeedDomain.Training, start + (uint)i);
        }
    }

    public static IEnumerable<uint> EvaluationSeeds(uint start, int count)
    {
        ValidateRange(start, count);
        for (var i = 0; i < count; i++)
        {
            yield return Create(SeedDomain.Evaluation, start + (uint)i);
        }
    }

    private static void ValidateRange(uint start, int count)
    {
        if (count < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(count));
        }

        if (start > MaxSeedIndex || (count > 0 && (ulong)start + (ulong)count - 1UL > MaxSeedIndex))
        {
            throw new ArgumentOutOfRangeException(nameof(count), "Seed range crosses the domain boundary.");
        }
    }
}
