namespace TSearch.Harness.Tests;

/// <summary>Ports <c>tests/test_config.py</c>.</summary>
public class ConfigTests
{
    [Fact]
    public void Defaults()
    {
        var config = new AgentConfig();

        Assert.Equal(0.7, config.Temperature);
        Assert.Equal(1.0, config.TopP);
        Assert.Equal(5, config.MaxRounds);
        Assert.Equal(16384, config.MaxTokensPerTurn);
        Assert.Equal(32768, config.BudgetTokens);
        Assert.Equal(0.75, config.HardLockRatio);
        Assert.Null(config.Model);
    }

    [Fact]
    public void FromYaml()
    {
        var config = AgentConfig.FromYamlText(
            """
            model: my-model
            max_rounds: 3
            temperature: 0.5
            """);

        Assert.Equal("my-model", config.Model);
        Assert.Equal(3, config.MaxRounds);
        Assert.Equal(0.5, config.Temperature);
        Assert.Equal(1.0, config.TopP);
    }

    [Fact]
    public void FromYamlIgnoresUnknownKeys()
    {
        var config = AgentConfig.FromYamlText("max_rounds: 3\nnot_a_field: 7\n");

        Assert.Equal(3, config.MaxRounds);
    }

    [Fact]
    public void EnvironmentOverride()
    {
        var config = new AgentConfig().FromEnvironment(new Dictionary<string, string?>
        {
            ["RETRIEVER_AGENT_MAX_ROUNDS"] = "2",
        });

        Assert.Equal(2, config.MaxRounds);
        Assert.Equal(32768, config.BudgetTokens);
    }

    [Fact]
    public void EnvironmentLeavesUnsetFieldsAlone()
    {
        var config = new AgentConfig { MaxRounds = 4 }.FromEnvironment(new Dictionary<string, string?>());

        Assert.Equal(4, config.MaxRounds);
    }

    [Fact]
    public void NonDefaultValuesReportsOnlyOverrides()
    {
        var diff = new AgentConfig { MaxRounds = 3, Model = "x" }.NonDefaultValues();

        Assert.Equal(new[] { "max_rounds", "model" }, diff.Keys.Order(StringComparer.Ordinal));
    }
}
