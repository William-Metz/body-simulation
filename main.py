"""Body-Mattress Pressure Simulator - Interactive Application."""
import numpy as np

from src.body import Body
from src.mattress import Mattress
from src.simulator import Simulator
from src.pressure import calculate_pressure
from src.visualizer import Visualizer
from src.presets import get_preset_names, get_preset


class Application:
    """Main application coordinating simulation and visualization."""

    def __init__(self, rows: int = 16, cols: int = 8):
        self.body = Body()
        self.mattress = Mattress(rows=rows, cols=cols)
        self.simulator = Simulator(self.body, self.mattress)
        self.visualizer = Visualizer(self.body, self.mattress)

        self._current_preset = "flat"

    def apply_preset(self, name: str) -> None:
        """Apply a mattress preset and re-simulate."""
        preset_func = get_preset(name)
        preset_func(self.mattress)
        self._current_preset = name

        # Reset body slightly above mattress
        self.simulator.reset_body_position()

        # Run settling simulation
        self.simulator.settle()

        # Update visualization
        self.visualizer.update_mattress_meshes()
        self.visualizer.update_body_meshes()

        # Calculate and display pressure
        pressures = calculate_pressure(self.body.segments, self.mattress)
        self.visualizer.update_pressure_display(pressures)

        # Force render to update display
        if self.visualizer._plotter is not None:
            self.visualizer._plotter.render()

    def _add_preset_buttons(self, plotter) -> None:
        """Add preset selection buttons to the plotter."""
        presets = get_preset_names()

        def make_callback(preset_name):
            def callback(state):
                # state is the checkbox boolean, we apply preset when checked
                if state:
                    print(f"Applying preset: {preset_name}")
                    self.apply_preset(preset_name)
            return callback

        # Add buttons for each preset
        for i, preset_name in enumerate(presets):
            plotter.add_checkbox_button_widget(
                make_callback(preset_name),
                value=False,
                position=(10, 10 + i * 40),
                size=30,
                border_size=2,
                color_on="green",
                color_off="gray",
            )
            plotter.add_text(
                preset_name,
                position=(50, 15 + i * 40),
                font_size=10,
                color="black"
            )

    def run(self) -> None:
        """Launch the interactive visualization."""
        plotter = self.visualizer.setup_plotter()

        # Add preset buttons
        self._add_preset_buttons(plotter)

        # Apply initial preset
        self.apply_preset("flat")

        # Add instructions text
        plotter.add_text(
            "Click checkboxes to change presets\n"
            "Left-drag: rotate | Right-drag: zoom | Middle-drag: pan",
            position="upper_right",
            font_size=10,
            color="black"
        )

        print("Body-Mattress Pressure Simulator")
        print("=" * 40)
        print("Available presets:", ", ".join(get_preset_names()))
        print("\nControls:")
        print("  - Click checkboxes on left to change presets")
        print("  - Left mouse: rotate view")
        print("  - Right mouse: zoom")
        print("  - Middle mouse: pan")
        print("  - 'q': quit")
        print("=" * 40)

        plotter.show()


def main():
    """Entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Body-Mattress Pressure Simulator")
    parser.add_argument("--rows", type=int, default=16, help="Number of mattress rows")
    parser.add_argument("--cols", type=int, default=8, help="Number of mattress columns")
    parser.add_argument("--preset", type=str, default="flat",
                        help=f"Initial preset: {', '.join(get_preset_names())}")

    args = parser.parse_args()

    app = Application(rows=args.rows, cols=args.cols)

    if args.preset != "flat":
        app._current_preset = args.preset

    app.run()


if __name__ == "__main__":
    main()
