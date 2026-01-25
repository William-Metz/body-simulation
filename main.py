"""Body-Mattress Pressure Simulator - Interactive Application."""
import numpy as np

from src.body import Body
from src.mattress import Mattress
from src.simulator import Simulator
from src.pressure import calculate_segment_pressures
from src.visualizer import Visualizer
from src.presets import (
    get_preset_names, get_preset,
    get_animated_preset_names, get_animated_preset
)


class Application:
    """Main application coordinating simulation and visualization."""

    def __init__(self, rows: int = 32, cols: int = 16):
        self.body = Body()
        # Smaller cells (5cm) for finer pressure resolution
        self.mattress = Mattress(rows=rows, cols=cols, column_width=0.05, column_depth=0.05)
        self.simulator = Simulator(self.body, self.mattress)
        self.visualizer = Visualizer(self.body, self.mattress)

        self._current_preset = "flat"

        # Animation state
        self._animation_active = False
        self._animation_preset = None
        self._animation_phase = 0.0
        self._animation_speed = 0.15  # Radians per frame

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
        pressures = calculate_segment_pressures(self.body.segments, self.mattress)
        self.visualizer.update_segment_pressure_display(pressures)

        # Force render to update display
        if self.visualizer._plotter is not None:
            self.visualizer._plotter.render()

    def start_animation(self, preset_name: str) -> None:
        """Start an animated wave preset."""
        self._animation_preset = get_animated_preset(preset_name)
        self._animation_phase = 0.0
        self._animation_active = True
        print(f"Started animation: {preset_name}")

    def stop_animation(self) -> None:
        """Stop the current animation."""
        self._animation_active = False
        self._animation_preset = None
        print("Animation stopped")

    def _animation_callback(self, step: int) -> None:
        """Timer callback for animation updates.

        Args:
            step: The timer step count (provided by PyVista)
        """
        if not self._animation_active or self._animation_preset is None:
            return

        # Update phase
        self._animation_phase += self._animation_speed

        # Apply animated preset with current phase
        self._animation_preset(self.mattress, self._animation_phase)

        # Quick settle (fewer iterations for smooth animation)
        self.simulator.reset_body_position()
        self.simulator.settle(max_iterations=20)

        # Update visualization
        self.visualizer.update_mattress_meshes()
        self.visualizer.update_body_meshes()

        # Calculate and display pressure
        pressures = calculate_segment_pressures(self.body.segments, self.mattress)
        self.visualizer.update_segment_pressure_display(pressures)

    def _add_preset_buttons(self, plotter) -> None:
        """Add preset selection buttons to the plotter."""
        static_presets = get_preset_names()
        animated_presets = get_animated_preset_names()

        def make_static_callback(preset_name):
            def callback(state):
                if state:
                    self.stop_animation()  # Stop any running animation
                    print(f"Applying preset: {preset_name}")
                    self.apply_preset(preset_name)
            return callback

        def make_animated_callback(preset_name):
            def callback(state):
                if state:
                    # Apply the wave preset directly with initial phase
                    preset_func = get_animated_preset(preset_name)
                    self._animation_preset = preset_func
                    self._animation_phase = 0.0
                    preset_func(self.mattress, 0.0)

                    # Settle and update
                    self.simulator.reset_body_position()
                    self.simulator.settle()
                    self.visualizer.update_mattress_meshes()
                    self.visualizer.update_body_meshes()
                    pressures = calculate_segment_pressures(self.body.segments, self.mattress)
                    self.visualizer.update_segment_pressure_display(pressures)
                    if self.visualizer._plotter is not None:
                        self.visualizer._plotter.render()
                    print(f"Applied {preset_name} - press SPACE to animate")
            return callback

        y_offset = 10

        # Add static preset buttons
        plotter.add_text(
            "Static Presets:",
            position=(10, y_offset + len(static_presets) * 40 + 5),
            font_size=10,
            color="black"
        )

        for i, preset_name in enumerate(static_presets):
            plotter.add_checkbox_button_widget(
                make_static_callback(preset_name),
                value=False,
                position=(10, y_offset + i * 40),
                size=30,
                border_size=2,
                color_on="green",
                color_off="gray",
            )
            plotter.add_text(
                preset_name,
                position=(50, y_offset + 5 + i * 40),
                font_size=10,
                color="black"
            )

        # Offset for animated presets
        y_offset += len(static_presets) * 40 + 40

        # Add animated preset buttons
        plotter.add_text(
            "Animated Waves:",
            position=(10, y_offset + len(animated_presets) * 40 + 5),
            font_size=10,
            color="blue"
        )

        for i, preset_name in enumerate(animated_presets):
            # Display name without 'wave_' prefix
            display_name = preset_name.replace("wave_", "")
            plotter.add_checkbox_button_widget(
                make_animated_callback(preset_name),
                value=False,
                position=(10, y_offset + i * 40),
                size=30,
                border_size=2,
                color_on="blue",
                color_off="gray",
            )
            plotter.add_text(
                display_name,
                position=(50, y_offset + 5 + i * 40),
                font_size=10,
                color="blue"
            )

    def _step_animation(self) -> None:
        """Advance animation by one frame."""
        if self._animation_preset is None:
            return

        self._animation_phase += self._animation_speed

        # Apply animated preset with current phase
        self._animation_preset(self.mattress, self._animation_phase)

        # Quick settle
        self.simulator.reset_body_position()
        self.simulator.settle(max_iterations=20)

        # Update visualization
        self.visualizer.update_mattress_meshes()
        self.visualizer.update_body_meshes()

        # Calculate and display pressure
        pressures = calculate_segment_pressures(self.body.segments, self.mattress)
        self.visualizer.update_segment_pressure_display(pressures)

        if self.visualizer._plotter is not None:
            self.visualizer._plotter.render()

    def run(self) -> None:
        """Launch the interactive visualization."""
        plotter = self.visualizer.setup_plotter()

        # Add preset buttons
        self._add_preset_buttons(plotter)

        # Apply initial preset
        self.apply_preset("flat")

        # Keyboard callback for stepping animation
        def key_space():
            if self._animation_preset is not None:
                self._step_animation()

        plotter.add_key_event("space", key_space)

        # Add instructions text
        plotter.add_text(
            "Click checkbox, then SPACE to animate\n"
            "Left-drag: rotate | Right-drag: zoom | Middle-drag: pan",
            position="upper_right",
            font_size=10,
            color="black"
        )

        print("Body-Mattress Pressure Simulator")
        print("=" * 40)
        print("Static presets:", ", ".join(get_preset_names()))
        print("Animated waves:", ", ".join(get_animated_preset_names()))
        print("\nControls:")
        print("  - Green checkboxes: static presets")
        print("  - Blue checkboxes: animated waves (click to apply)")
        print("  - SPACE: step wave animation forward")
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
    parser.add_argument("--rows", type=int, default=32, help="Number of mattress rows")
    parser.add_argument("--cols", type=int, default=16, help="Number of mattress columns")
    parser.add_argument("--preset", type=str, default="flat",
                        help=f"Initial preset: {', '.join(get_preset_names())}")

    args = parser.parse_args()

    app = Application(rows=args.rows, cols=args.cols)

    if args.preset != "flat":
        app._current_preset = args.preset

    app.run()


if __name__ == "__main__":
    main()
