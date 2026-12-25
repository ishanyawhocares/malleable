from malleable.report import markdown_table, plot_curves
from malleable.train import train


def test_table_and_plot(cfg, tmp_path):
    train(cfg)
    table = markdown_table([cfg.out_dir])
    assert "final/paraphrase" in table
    out = tmp_path / "curves.png"
    plot_curves([cfg.out_dir], str(out))
    assert out.exists()
