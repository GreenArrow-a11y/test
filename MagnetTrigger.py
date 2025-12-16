"""
MagnetTrigger - Advanced triggering system with integrated aim assist
Combines Mode 2 range detection with configurable aimbot movement
"""

import threading
import time
import math
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass

@dataclass
class MagnetTriggerConfig:
    """Configuration for MagnetTrigger system"""
    # Enable/Disable
    enabled: bool = False
    always_on: bool = False
    magnet_key: int = 0  # 0=Left, 1=Right, 2=Middle, 3=Side4, 4=Side5
    
    # Trigger Range Detection Settings
    trigger_range_x: float = 50.0
    trigger_range_y: float = 50.0
    
    # Move Range Settings (for aim assist)
    move_range_x: float = 100.0
    move_range_y: float = 100.0
    
    # Debug Visualization
    show_in_debug: bool = False
    
    # Burst Fire Settings
    burst_count: int = 3
    burst_interval_ms: int = 50
    hold_ms: int = 30
    with_rcs: bool = False  # Enable RCS during burst fire
    head_only: bool = False  # Only fire when head is detected
    
    # Timing
    delay_ms: int = 30
    cooldown_ms: int = 120
    
    # Aimbot Settings
    aim_mode: str = "normal"  # normal, bezier, silent, smooth, ncaf
    aim_speed_x: float = 0.5
    aim_speed_y: float = 0.5
    
    # Height Targeting
    height_targeting_enabled: bool = True
    target_height: float = 0.5
    height_deadzone_enabled: bool = True
    deadzone_min: float = 0.0
    deadzone_max: float = 0.235
    deadzone_tolerance: float = 0.02
    
    # X-Center Targeting
    x_center_enabled: bool = False
    x_center_tolerance: float = 10.0
    
    # Mouse Movement Multipliers
    mouse_multiplier: float = 1.0
    mouse_multiplier_x: float = 1.0
    mouse_multiplier_y: float = 1.0


class MagnetTrigger:
    """
    MagnetTrigger system that combines:
    - Mode 2 range detection triggering
    - Configurable aimbot movement
    - Independent settings from main aimbot
    """
    
    def __init__(self):
        self.config = MagnetTriggerConfig()
        self._last_trigger_time = 0.0
        self._in_zone_since = 0.0
        self._burst_firing = False
        self._burst_lock = threading.Lock()
        self._aim_lock = threading.Lock()
        self._key_was_pressed = False  # Track if key was pressed last frame
        self._delay_active = False  # Track if we're currently in delay countdown
        
    def is_enabled(self) -> bool:
        """Check if MagnetTrigger is enabled"""
        return self.config.enabled
    
    def is_key_pressed(self, key_state: bool) -> bool:
        """Check if magnet key is pressed or always_on is enabled"""
        return self.config.always_on or key_state
    
    def check_target_in_trigger_range(self, target: Dict, screen_center_x: float, screen_center_y: float) -> bool:
        """
        Check if target is within the trigger range boundaries.
        
        Args:
            target: Target dictionary with bbox coordinates
            screen_center_x: Screen center X coordinate
            screen_center_y: Screen center Y coordinate
            
        Returns:
            bool: True if target touches the trigger range boundaries
        """
        x1, y1, x2, y2 = target['x1'], target['y1'], target['x2'], target['y2']
        
        # Calculate boundaries based on trigger range settings
        left_bound = screen_center_x - self.config.trigger_range_x
        right_bound = screen_center_x + self.config.trigger_range_x
        top_bound = screen_center_y - self.config.trigger_range_y
        bottom_bound = screen_center_y + self.config.trigger_range_y
        
        # Check if target bbox intersects with trigger range boundaries
        x_in_range = (x1 <= right_bound) and (x2 >= left_bound)
        y_in_range = (y1 <= bottom_bound) and (y2 >= top_bound)
        
        return x_in_range and y_in_range
    
    def check_target_in_move_range(self, target: Dict, screen_center_x: float, screen_center_y: float) -> bool:
        """
        Check if target is within the move range boundaries.
        
        Args:
            target: Target dictionary with bbox coordinates
            screen_center_x: Screen center X coordinate
            screen_center_y: Screen center Y coordinate
            
        Returns:
            bool: True if target touches the move range boundaries
        """
        x1, y1, x2, y2 = target['x1'], target['y1'], target['x2'], target['y2']
        
        # Calculate boundaries based on move range settings
        left_bound = screen_center_x - self.config.move_range_x
        right_bound = screen_center_x + self.config.move_range_x
        top_bound = screen_center_y - self.config.move_range_y
        bottom_bound = screen_center_y + self.config.move_range_y
        
        # Check if target bbox intersects with move range boundaries
        x_in_range = (x1 <= right_bound) and (x2 >= left_bound)
        y_in_range = (y1 <= bottom_bound) and (y2 >= top_bound)
        
        return x_in_range and y_in_range
    
    def select_best_target(self, targets: List[Dict], screen_center_x: float, screen_center_y: float) -> Optional[Dict]:
        """
        Select the best target based on distance to screen center.
        
        Args:
            targets: List of target dictionaries
            screen_center_x: Screen center X coordinate
            screen_center_y: Screen center Y coordinate
            
        Returns:
            Best target or None
        """
        if not targets:
            return None
        
        # Calculate distance for each target
        for target in targets:
            center_x = (target['x1'] + target['x2']) / 2
            center_y = (target['y1'] + target['y2']) / 2
            dist = math.hypot(center_x - screen_center_x, center_y - screen_center_y)
            target['dist'] = dist
        
        # Return closest target
        return min(targets, key=lambda t: t['dist'])
    
    def calculate_aim_offset(self, target: Dict, screen_center_x: float, screen_center_y: float) -> Tuple[float, float]:
        """
        Calculate the aim offset to the target with height targeting.
        
        Args:
            target: Target dictionary
            screen_center_x: Screen center X coordinate
            screen_center_y: Screen center Y coordinate
            
        Returns:
            Tuple of (offset_x, offset_y)
        """
        x1, y1, x2, y2 = target['x1'], target['y1'], target['x2'], target['y2']
        
        # Calculate center X
        target_x = (x1 + x2) / 2
        
        # Calculate target Y with height targeting
        if self.config.height_targeting_enabled:
            bbox_height = y2 - y1
            # Target height is ratio from BOTTOM (0.0 = bottom, 1.0 = top) - matching main aimbot
            target_y = y2 - (bbox_height * self.config.target_height)
            
            # Apply deadzone if enabled
            if self.config.height_deadzone_enabled:
                current_ratio = self.config.target_height
                
                # Check if within deadzone
                in_deadzone = (self.config.deadzone_min <= current_ratio <= self.config.deadzone_max)
                
                if in_deadzone:
                    # Within deadzone - reduce or eliminate vertical movement
                    tolerance = self.config.deadzone_tolerance
                    
                    if abs(target_y - screen_center_y) < tolerance * bbox_height:
                        # Very close to target - no movement
                        target_y = screen_center_y
        else:
            # No height targeting - use center
            target_y = (y1 + y2) / 2
        
        # Apply X-center targeting if enabled
        if self.config.x_center_enabled:
            x_diff = abs(target_x - screen_center_x)
            if x_diff < self.config.x_center_tolerance:
                target_x = screen_center_x
        
        # Calculate offsets
        offset_x = target_x - screen_center_x
        offset_y = target_y - screen_center_y
        
        # Apply multipliers
        offset_x *= self.config.mouse_multiplier * self.config.mouse_multiplier_x
        offset_y *= self.config.mouse_multiplier * self.config.mouse_multiplier_y
        
        return offset_x, offset_y
    
    def should_fire(self) -> Tuple[bool, str]:
        """
        Check if should fire based on delay and cooldown timing.
        
        Returns:
            Tuple of (should_fire, status_message)
        """
        now = time.time() * 1000  # Convert to milliseconds
        
        # Check cooldown
        time_since_last_fire = now - self._last_trigger_time
        if time_since_last_fire < self.config.cooldown_ms:
            cooldown_remaining = self.config.cooldown_ms - time_since_last_fire
            return False, f"COOLDOWN ({cooldown_remaining:.0f}ms)"
        
        # Only start delay on first entry (when key was just pressed)
        if self._in_zone_since == 0.0:
            self._in_zone_since = now
            self._delay_active = True
            return False, "WAITING"
        
        # If delay is already satisfied from previous key press, fire immediately
        if not self._delay_active:
            return True, "READY"
        
        # Otherwise, check if delay time has passed
        time_in_zone = now - self._in_zone_since
        if time_in_zone < self.config.delay_ms:
            return False, f"WAITING ({time_in_zone:.0f}/{self.config.delay_ms}ms)"
        
        # Delay satisfied, mark it as complete
        self._delay_active = False
        return True, "READY"
    
    def reset_timing(self):
        """Reset timing variables"""
        self._in_zone_since = 0.0
        self._delay_active = False
    
    def update_key_state(self, key_pressed: bool):
        """
        Update key press state and reset delay when key is released.
        
        Args:
            key_pressed: Current state of the magnet key
        """
        key_just_released = not key_pressed and self._key_was_pressed
        self._key_was_pressed = key_pressed
        
        # Reset delay when key is released
        if key_just_released:
            self._in_zone_since = 0.0
            self._delay_active = False
    
    def mark_fired(self):
        """Mark that a shot was fired"""
        self._last_trigger_time = time.time() * 1000
        self._in_zone_since = 0.0
    
    def can_start_burst(self) -> bool:
        """Check if a burst can be started (not already firing)"""
        with self._burst_lock:
            return not self._burst_firing
    
    def start_burst_fire(self, mouse_controller, callback=None):
        """
        Start burst fire in a separate thread.
        
        Args:
            mouse_controller: Mouse controller instance
            callback: Optional callback function called after burst completes
        """
        with self._burst_lock:
            if self._burst_firing:
                return False
            self._burst_firing = True
        
        def burst_thread():
            try:
                self._execute_burst(mouse_controller)
                if callback:
                    callback()
            finally:
                with self._burst_lock:
                    self._burst_firing = False
        
        thread = threading.Thread(target=burst_thread, daemon=True)
        thread.start()
        return True
    
    def _execute_burst(self, mouse_controller):
        """Execute burst fire sequence with optional RCS support"""
        try:
            from mouse import makcu_lock, is_connected, makcu as mouse_device
            
            if not is_connected or not mouse_device:
                print("[WARN] MagnetTrigger: Burst fire failed - Device not connected")
                return
            
            # Import RCS function if needed
            if self.config.with_rcs:
                try:
                    from config import config as app_config
                    rcs_enabled = getattr(app_config, 'rcs_enabled', False)
                    rcs_mode = getattr(app_config, 'rcs_mode', 'simple')
                except:
                    rcs_enabled = False
                    rcs_mode = 'simple'
            else:
                rcs_enabled = False
            
            for i in range(self.config.burst_count):
                try:
                    # Press mouse button
                    with makcu_lock:
                        mouse_device.write(b"km.left(1)\r")
                        mouse_device.flush()
                    
                    # Hold with RCS if enabled
                    if self.config.with_rcs and rcs_enabled:
                        # Apply RCS during hold time
                        self._apply_rcs_during_hold(mouse_controller, self.config.hold_ms, rcs_mode)
                    else:
                        # Just wait without RCS
                        time.sleep(self.config.hold_ms / 1000.0)
                    
                    # Release mouse button
                    with makcu_lock:
                        mouse_device.write(b"km.left(0)\r")
                        mouse_device.flush()
                    
                    print(f"[MAGNETTRIGGER] Burst shot {i+1}/{self.config.burst_count} {'(with RCS)' if self.config.with_rcs and rcs_enabled else ''}")
                    
                    # Wait for next shot
                    if i < self.config.burst_count - 1:
                        time.sleep(self.config.burst_interval_ms / 1000.0)
                        
                except Exception as e:
                    print(f"[WARN] MagnetTrigger: Burst shot {i+1} failed: {e}")
                    # Ensure button is released
                    try:
                        with makcu_lock:
                            mouse_device.write(b"km.left(0)\r")
                            mouse_device.flush()
                    except:
                        pass
                        
        except Exception as e:
            print(f"[ERROR] MagnetTrigger: Burst fire thread failed: {e}")
    
    def _apply_rcs_during_hold(self, mouse_controller, hold_ms: int, rcs_mode: str):
        """
        Apply RCS compensation during the hold period using proper RCS settings.
        Respects RCS ADS Only and Disable Aimbot Y settings.
        
        Args:
            mouse_controller: Mouse controller instance
            hold_ms: Hold time in milliseconds
            rcs_mode: RCS mode ('simple' or 'game')
        """
        try:
            from config import config as app_config
            from mouse import is_button_pressed
            import random
            
            # Check ADS Only setting
            rcs_ads_only = getattr(app_config, 'rcs_ads_only', False)
            if rcs_ads_only:
                # Check if right mouse button (ADS) is pressed
                is_ads_active = is_button_pressed(1)  # Right mouse button = index 1
                if not is_ads_active:
                    # ADS required but not active, skip RCS and just wait
                    print("[DEBUG] MagnetTrigger RCS: ADS Only enabled but ADS not active, skipping RCS")
                    time.sleep(hold_ms / 1000.0)
                    return
            
            # Note: "Disable Aimbot Y" affects AIMBOT Y-axis movement, NOT RCS
            # RCS should always work normally regardless of this setting
            
            hold_seconds = hold_ms / 1000.0
            start_time = time.time()
            elapsed = 0.0
            
            if rcs_mode == 'simple':
                # Simple RCS mode - use X/Y strength and delay settings
                x_strength = getattr(app_config, 'rcs_x_strength', 1.0)
                x_delay = getattr(app_config, 'rcs_x_delay', 0.010)
                y_random_enabled = getattr(app_config, 'rcs_y_random_enabled', False)
                y_random_strength = getattr(app_config, 'rcs_y_random_strength', 0.5)
                y_random_delay = getattr(app_config, 'rcs_y_random_delay', 0.020)
                
                last_x_time = 0.0
                last_y_time = 0.0
                
                # Apply RCS in a loop during hold time
                while elapsed < hold_seconds:
                    current_elapsed = elapsed
                    x_movement = 0
                    y_movement = 0
                    
                    # Apply X-axis (downward) compensation at intervals
                    # RCS always works normally, regardless of "Disable Aimbot Y" setting
                    if current_elapsed >= x_delay and (current_elapsed - last_x_time) >= x_delay:
                        y_movement += x_strength  # Downward is positive Y
                        last_x_time = current_elapsed
                    
                    # Apply Y-axis (horizontal jitter) if enabled
                    if y_random_enabled and current_elapsed >= y_random_delay and (current_elapsed - last_y_time) >= y_random_delay:
                        x_movement += random.uniform(-y_random_strength, y_random_strength)
                        last_y_time = current_elapsed
                    
                    # Apply movement if any
                    if abs(x_movement) > 0 or abs(y_movement) > 0:
                        mouse_controller.move(int(x_movement), int(y_movement))
                    
                    # Small sleep to avoid busy loop
                    time.sleep(0.001)
                    elapsed = time.time() - start_time
                
                # Sleep any remaining time
                remaining = hold_seconds - elapsed
                if remaining > 0:
                    time.sleep(remaining)
            
            elif rcs_mode == 'game':
                # Game-based RCS mode - use recoil pattern from file
                try:
                    # Import recoil loader
                    import sys
                    import os
                    sys.path.insert(0, os.path.dirname(__file__))
                    from recoil_loader import load_recoil_data
                    
                    current_game = getattr(app_config, 'rcs_game', '')
                    current_weapon = getattr(app_config, 'rcs_weapon', '')
                    
                    if current_game and current_weapon:
                        # Load recoil data
                        recoil_data = load_recoil_data(current_game, current_weapon)
                        
                        if recoil_data:
                            # Get weapon-specific multipliers
                            multipliers = app_config.get_weapon_multipliers(current_game, current_weapon)
                            x_mult = multipliers.get('x_mult', 1.0)
                            y_mult = multipliers.get('y_mult', 1.0)
                            x_time_mult = multipliers.get('x_time_mult', 1.0)
                            
                            # Apply recoil pattern during hold time
                            bullet_index = 0
                            last_bullet_time = time.time()
                            
                            while elapsed < hold_seconds and bullet_index < len(recoil_data):
                                delay_ms, dx, dy = recoil_data[bullet_index]
                                
                                # Apply time multiplier to delay
                                actual_delay = (delay_ms / 1000.0) * x_time_mult
                                
                                # Wait for bullet delay
                                time_since_last = time.time() - last_bullet_time
                                if time_since_last >= actual_delay:
                                    # Apply bullet's recoil compensation
                                    # RCS always works normally, regardless of "Disable Aimbot Y" setting
                                    x_movement = int(dx * x_mult)
                                    y_movement = int(dy * y_mult)
                                    
                                    if abs(x_movement) > 0 or abs(y_movement) > 0:
                                        mouse_controller.move(x_movement, y_movement)
                                    
                                    bullet_index += 1
                                    last_bullet_time = time.time()
                                
                                # Small sleep
                                time.sleep(0.001)
                                elapsed = time.time() - start_time
                            
                            # Sleep any remaining time
                            remaining = hold_seconds - elapsed
                            if remaining > 0:
                                time.sleep(remaining)
                        else:
                            print(f"[WARN] MagnetTrigger RCS: No recoil data for {current_game}/{current_weapon}, skipping RCS")
                            time.sleep(hold_seconds)
                    else:
                        print(f"[WARN] MagnetTrigger RCS: Game or weapon not selected, skipping RCS")
                        time.sleep(hold_seconds)
                
                except Exception as e:
                    print(f"[ERROR] MagnetTrigger RCS game mode: {e}")
                    # Fallback to just waiting
                    remaining = hold_seconds - (time.time() - start_time)
                    if remaining > 0:
                        time.sleep(remaining)
            
            else:
                # Unknown mode, just wait
                time.sleep(hold_seconds)
        
        except Exception as e:
            print(f"[ERROR] MagnetTrigger RCS: {e}")
            # Ensure we at least wait the hold time
            try:
                time.sleep(hold_ms / 1000.0)
            except:
                pass
    
    def execute_aim_movement(self, offset_x: float, offset_y: float, mouse_controller):
        """
        Execute aim movement based on selected aim mode.
        
        Args:
            offset_x: X offset to move
            offset_y: Y offset to move
            mouse_controller: Mouse controller instance
        """
        with self._aim_lock:
            try:
                mode = self.config.aim_mode.lower()
                
                if mode == "normal":
                    self._aim_normal(offset_x, offset_y, mouse_controller)
                elif mode == "bezier":
                    self._aim_bezier(offset_x, offset_y, mouse_controller)
                elif mode == "silent":
                    self._aim_silent(offset_x, offset_y, mouse_controller)
                elif mode == "smooth":
                    self._aim_smooth(offset_x, offset_y, mouse_controller)
                elif mode == "ncaf":
                    self._aim_ncaf(offset_x, offset_y, mouse_controller)
                else:
                    # Default to normal
                    self._aim_normal(offset_x, offset_y, mouse_controller)
                    
            except Exception as e:
                print(f"[ERROR] MagnetTrigger: Aim movement failed: {e}")
    
    def _aim_normal(self, offset_x: float, offset_y: float, mouse_controller):
        """Normal aim mode - direct movement"""
        from config import config
        
        # Apply MagnetTrigger's aim speed
        move_x = offset_x * self.config.aim_speed_x
        move_y = offset_y * self.config.aim_speed_y
        
        # Apply X-axis offset
        move_x += getattr(config, 'x_center_offset_px', 0)
        
        # Apply smoothing (in-game sensitivity)
        smoothing = getattr(config, 'in_game_sens', 1.3)
        move_x /= smoothing
        move_y /= smoothing
        
        # Apply mouse movement multipliers
        if getattr(config, 'mouse_movement_enabled_x', True):
            move_x *= getattr(config, 'mouse_movement_multiplier_x', 1.0)
        else:
            move_x = 0
            
        if getattr(config, 'mouse_movement_enabled_y', True):
            move_y *= getattr(config, 'mouse_movement_multiplier_y', 1.0)
        else:
            move_y = 0
        
        # Convert to integers and move
        move_x = int(move_x)
        move_y = int(move_y)
        
        if abs(move_x) > 0 or abs(move_y) > 0:
            mouse_controller.move(move_x, move_y)
    
    def _aim_bezier(self, offset_x: float, offset_y: float, mouse_controller):
        """Bezier aim mode - smooth curved movement"""
        from config import config
        
        try:
            from windmouse_smooth import smooth_aimer
            
            # Apply MagnetTrigger's aim speed
            move_x = offset_x * self.config.aim_speed_x
            move_y = offset_y * self.config.aim_speed_y
            
            # Apply X-axis offset
            move_x += getattr(config, 'x_center_offset_px', 0)
            
            # Apply smoothing (in-game sensitivity)
            smoothing = getattr(config, 'in_game_sens', 1.3)
            move_x /= smoothing
            move_y /= smoothing
            
            # Apply mouse movement multipliers
            if getattr(config, 'mouse_movement_enabled_x', True):
                move_x *= getattr(config, 'mouse_movement_multiplier_x', 1.0)
            else:
                move_x = 0
                
            if getattr(config, 'mouse_movement_enabled_y', True):
                move_y *= getattr(config, 'mouse_movement_multiplier_y', 1.0)
            else:
                move_y = 0
            
            smooth_aimer(move_x, move_y, mouse_controller)
        except:
            # Fallback to normal
            self._aim_normal(offset_x, offset_y, mouse_controller)
    
    def _aim_silent(self, offset_x: float, offset_y: float, mouse_controller):
        """Silent aim mode - instant snap (be careful!)"""
        from config import config
        
        # Apply MagnetTrigger's aim speed (for silent mode, usually 1.0 or direct)
        move_x = offset_x * self.config.aim_speed_x
        move_y = offset_y * self.config.aim_speed_y
        
        # Apply X-axis offset
        move_x += getattr(config, 'x_center_offset_px', 0)
        
        # Apply smoothing (in-game sensitivity)
        smoothing = getattr(config, 'in_game_sens', 1.3)
        move_x /= smoothing
        move_y /= smoothing
        
        # Apply mouse movement multipliers
        if getattr(config, 'mouse_movement_enabled_x', True):
            move_x *= getattr(config, 'mouse_movement_multiplier_x', 1.0)
        else:
            move_x = 0
            
        if getattr(config, 'mouse_movement_enabled_y', True):
            move_y *= getattr(config, 'mouse_movement_multiplier_y', 1.0)
        else:
            move_y = 0
        
        move_x = int(move_x)
        move_y = int(move_y)
        
        if abs(move_x) > 0 or abs(move_y) > 0:
            mouse_controller.move(move_x, move_y)
    
    def _aim_smooth(self, offset_x: float, offset_y: float, mouse_controller):
        """Smooth aim mode - gradual movement"""
        from config import config
        
        # Apply MagnetTrigger's aim speed
        move_x = offset_x * self.config.aim_speed_x
        move_y = offset_y * self.config.aim_speed_y
        
        # Apply X-axis offset
        move_x += getattr(config, 'x_center_offset_px', 0)
        
        # Apply smoothing (in-game sensitivity)
        smoothing = getattr(config, 'in_game_sens', 1.3)
        move_x /= smoothing
        move_y /= smoothing
        
        # Apply mouse movement multipliers
        if getattr(config, 'mouse_movement_enabled_x', True):
            move_x *= getattr(config, 'mouse_movement_multiplier_x', 1.0)
        else:
            move_x = 0
            
        if getattr(config, 'mouse_movement_enabled_y', True):
            move_y *= getattr(config, 'mouse_movement_multiplier_y', 1.0)
        else:
            move_y = 0
        
        # Implement smooth movement with multiple steps
        steps = 5
        step_x = move_x / steps
        step_y = move_y / steps
        
        for _ in range(steps):
            if abs(step_x) > 0 or abs(step_y) > 0:
                mouse_controller.move(int(step_x), int(step_y))
                time.sleep(0.001)  # Small delay between steps
    
    def _aim_ncaf(self, offset_x: float, offset_y: float, mouse_controller):
        """NCAF aim mode - uses NCAF controller if available"""
        # For now, fallback to normal
        # NCAF integration would require more complex logic
        self._aim_normal(offset_x, offset_y, mouse_controller)
    
    def get_status_color(self, status: str) -> Tuple[int, int, int]:
        """Get color for status display"""
        status_colors = {
            "INACTIVE": (128, 128, 128),
            "STANDBY": (255, 255, 0),
            "ACTIVE": (0, 255, 0),
            "AIMING": (255, 165, 0),
            "WAITING": (255, 255, 0),
            "READY": (0, 255, 0),
            "FIRING": (0, 255, 0),
            "BURST_FIRING": (0, 255, 0),
            "COOLDOWN": (255, 0, 0),
            "ERROR": (255, 0, 255)
        }
        return status_colors.get(status.split()[0], (255, 255, 255))


# Global instance
_magnet_trigger = None

def get_magnet_trigger() -> MagnetTrigger:
    """Get or create global MagnetTrigger instance"""
    global _magnet_trigger
    if _magnet_trigger is None:
        _magnet_trigger = MagnetTrigger()
        # Load settings from config if available
        try:
            from config import config
            _magnet_trigger.config.enabled = getattr(config, "magnet_trigger_enabled", False)
            _magnet_trigger.config.always_on = getattr(config, "magnet_trigger_always_on", False)
            _magnet_trigger.config.magnet_key = getattr(config, "magnet_trigger_key", 0)
            _magnet_trigger.config.trigger_range_x = getattr(config, "magnet_trigger_range_x", 50.0)
            _magnet_trigger.config.trigger_range_y = getattr(config, "magnet_trigger_range_y", 50.0)
            _magnet_trigger.config.move_range_x = getattr(config, "magnet_move_range_x", 100.0)
            _magnet_trigger.config.move_range_y = getattr(config, "magnet_move_range_y", 100.0)
            _magnet_trigger.config.show_in_debug = getattr(config, "magnet_trigger_show_debug", False)
            _magnet_trigger.config.delay_ms = getattr(config, "magnet_trigger_delay_ms", 30)
            _magnet_trigger.config.cooldown_ms = getattr(config, "magnet_trigger_cooldown_ms", 120)
            _magnet_trigger.config.burst_count = getattr(config, "magnet_trigger_burst_count", 3)
            _magnet_trigger.config.burst_interval_ms = getattr(config, "magnet_trigger_burst_interval_ms", 50)
            _magnet_trigger.config.hold_ms = getattr(config, "magnet_trigger_hold_ms", 30)
            _magnet_trigger.config.with_rcs = getattr(config, "magnet_trigger_with_rcs", False)
            _magnet_trigger.config.head_only = getattr(config, "magnet_trigger_head_only", False)
            _magnet_trigger.config.aim_mode = getattr(config, "magnet_trigger_aim_mode", "normal")
            _magnet_trigger.config.aim_speed_x = getattr(config, "magnet_trigger_aim_speed_x", 0.5)
            _magnet_trigger.config.aim_speed_y = getattr(config, "magnet_trigger_aim_speed_y", 0.5)
            _magnet_trigger.config.height_targeting_enabled = getattr(config, "magnet_trigger_height_targeting_enabled", True)
            _magnet_trigger.config.target_height = getattr(config, "magnet_trigger_target_height", 0.5)
            _magnet_trigger.config.height_deadzone_enabled = getattr(config, "magnet_trigger_height_deadzone_enabled", True)
            _magnet_trigger.config.deadzone_min = getattr(config, "magnet_trigger_deadzone_min", 0.0)
            _magnet_trigger.config.deadzone_max = getattr(config, "magnet_trigger_deadzone_max", 0.235)
        except Exception as e:
            print(f"[WARN] Failed to load MagnetTrigger config: {e}")
    return _magnet_trigger

