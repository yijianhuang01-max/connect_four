from __future__ import annotations

import sys
from dataclasses import dataclass

import pygame
import numpy as np

import constants
from agents import ModelAgent, ModelChoice, list_model_choices
from core.config import GameConfig
from core.game import ConnectNGame


BACKGROUND = (248, 246, 240)
GRID_COLOR = (54, 81, 94)
TEXT_COLOR = (33, 33, 33)
RED_COLOR = (207, 63, 55)
BLUE_COLOR = (67, 111, 201)
EMPTY_COLOR = (220, 220, 220)
ACCENT_COLOR = (236, 201, 75)


@dataclass
class Layout:
    cell: int
    margin: int
    header: int
    footer: int

    @property
    def width(self) -> int:
        size = constants.BOARD_SIZE
        return size * self.cell + (size + 1) * self.margin

    @property
    def height(self) -> int:
        size = constants.BOARD_SIZE
        return self.header + size * self.cell + (size + 1) * self.margin + self.footer


class ConnectNApp:
    def __init__(self):
        pygame.init()
        self.config = GameConfig()
        self.game = ConnectNGame(self.config)
        self.layout = Layout(cell=constants.GRID_CELL_SIZE, margin=10, header=90, footer=120)
        self.screen = pygame.display.set_mode((self.layout.width, self.layout.height))
        pygame.display.set_caption(f"3D Connect-{self.config.win_length}")
        self.title_font = pygame.font.Font(None, 36)
        self.body_font = pygame.font.Font(None, 26)
        self.small_font = pygame.font.Font(None, 20)

    def run(self):
        while True:
            mode = self._choose_mode()
            if mode is None:
                return
            human_player = None
            agents_by_player: dict[int, ModelAgent] = {}
            if mode == "PVA":
                human_player = self._choose_first_player()
                if human_player is None:
                    return
                choice = self._choose_model(f"{'Blue' if human_player == constants.RED else 'Red'} AI")
                if choice is None:
                    continue
                ai_player = constants.BLUE if human_player == constants.RED else constants.RED
                agents_by_player[ai_player] = ModelAgent(choice.path)
            elif mode == "AVA":
                red_choice = self._choose_model("Red AI")
                if red_choice is None:
                    continue
                blue_choice = self._choose_model("Blue AI")
                if blue_choice is None:
                    continue
                agents_by_player[constants.RED] = ModelAgent(red_choice.path)
                agents_by_player[constants.BLUE] = ModelAgent(blue_choice.path)
            self._play_game(mode, human_player, agents_by_player)

    def _draw_text_center(self, text: str, y: int, color=TEXT_COLOR, font=None):
        font = font or self.body_font
        surface = font.render(text, True, color)
        self.screen.blit(surface, (self.layout.width // 2 - surface.get_width() // 2, y))

    def _draw_text_left(self, text: str, x: int, y: int, color=TEXT_COLOR, font=None):
        font = font or self.body_font
        surface = font.render(text, True, color)
        self.screen.blit(surface, (x, y))

    def _choose_mode(self):
        while True:
            self.screen.fill(BACKGROUND)
            self._draw_text_center(f"3D Connect-{self.config.win_length}", 18, font=self.title_font)
            self._draw_text_center("Choose mode", 56)
            option_font = self.body_font
            self._draw_text_center("[1] Player VS Player", 130, font=option_font)
            self._draw_text_center("[2] Player VS AI", 170, font=option_font)
            self._draw_text_center("[3] AI VS AI", 210, font=option_font)
            self._draw_text_center("[Esc] Quit", 250, font=self.small_font)
            pygame.display.flip()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return None
                    if event.key == pygame.K_1:
                        return "PVP"
                    if event.key == pygame.K_2:
                        return "PVA"
                    if event.key == pygame.K_3:
                        return "AVA"

    def _choose_first_player(self):
        while True:
            self.screen.fill(BACKGROUND)
            self._draw_text_center("Player vs AI", 24, font=self.title_font)
            self._draw_text_center("[R] Human moves first", 110, color=RED_COLOR)
            self._draw_text_center("[B] AI moves first", 150, color=BLUE_COLOR)
            self._draw_text_center(
                "Be sure to use the English input method to type R and B",
                188,
                font=self.small_font,
            )
            self._draw_text_center("[Esc] Back", 210, font=self.small_font)
            pygame.display.flip()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return None
                    if event.key == pygame.K_r:
                        return constants.RED
                    if event.key == pygame.K_b:
                        return constants.BLUE

    def _draw_model_selector(self, title: str, choices: list[ModelChoice], selected_index: int):
        self.screen.fill(BACKGROUND)
        self._draw_text_center(title, 16, font=self.title_font)
        self._draw_text_center(
            f"Select checkpoint for board size {self.config.board_size}",
            52,
            font=self.small_font,
        )
        list_top = 94
        row_height = 64
        visible_rows = 6
        start_index = max(0, min(selected_index - visible_rows // 2, max(0, len(choices) - visible_rows)))
        end_index = min(len(choices), start_index + visible_rows)
        for visible_offset, choice_index in enumerate(range(start_index, end_index)):
            choice = choices[choice_index]
            top = list_top + visible_offset * row_height
            rect = pygame.Rect(18, top, self.layout.width - 36, row_height - 8)
            fill_color = (255, 255, 255) if choice_index != selected_index else (255, 246, 205)
            border_color = GRID_COLOR if choice_index != selected_index else ACCENT_COLOR
            pygame.draw.rect(self.screen, fill_color, rect, border_radius=10)
            pygame.draw.rect(self.screen, border_color, rect, width=3 if choice_index == selected_index else 2, border_radius=10)
            stage_text = "stage=n/a"
            if choice.stage is not None:
                stage_text = f"stage={choice.stage}:{choice.stage_step}" if choice.stage_step is not None else f"stage={choice.stage}"
            score_text = f"score={choice.score:.4f}" if choice.score is not None else "score=n/a"
            self._draw_text_left(
                f"#{choice.ordinal}  {choice.filename}",
                rect.left + 12,
                rect.top + 10,
                font=self.small_font,
            )
            self._draw_text_left(
                f"{score_text}  {stage_text}",
                rect.left + 12,
                rect.top + 34,
                color=GRID_COLOR,
                font=self.small_font,
            )
        help_y = self.layout.height - self.layout.footer + 20
        self._draw_text_center("[Up/Down] Move  [Enter] Confirm", help_y, font=self.small_font)
        self._draw_text_center("[Esc] Back", help_y + 28, font=self.small_font)
        pygame.display.flip()

    def _show_no_models_screen(self):
        while True:
            self.screen.fill(BACKGROUND)
            self._draw_text_center("No Compatible Model", 40, font=self.title_font)
            self._draw_text_center(
                f"No checkpoint for BOARD_SIZE={self.config.board_size} was found in models/",
                118,
                font=self.small_font,
            )
            self._draw_text_center("[Esc] Back", 184, font=self.small_font)
            pygame.display.flip()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    return None

    def _choose_model(self, title: str):
        choices = list_model_choices(board_size=self.config.board_size)
        if not choices:
            self._show_no_models_screen()
            return None
        selected_index = 0
        while True:
            self._draw_model_selector(title, choices, selected_index)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key == pygame.K_UP:
                    selected_index = max(0, selected_index - 1)
                if event.key == pygame.K_DOWN:
                    selected_index = min(len(choices) - 1, selected_index + 1)
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    return choices[selected_index]

    def _board_rect(self):
        top = self.layout.header
        size = self.config.board_size
        height = size * self.layout.cell + (size + 1) * self.layout.margin
        return pygame.Rect(0, top, self.layout.width, height)

    def _draw_board(self, state, message: str):
        self.screen.fill(BACKGROUND)
        self._draw_text_center(f"3D Connect-{self.config.win_length}", 16, font=self.title_font)
        turn_text = "Red" if state.current_player == constants.RED else "Blue"
        status = f"Turn: {turn_text}" if not state.done else "Game finished"
        self._draw_text_center(status, 48, font=self.small_font)
        if state.last_action is not None:
            y, x = self.game.action_to_coords(state.last_action)
            self._draw_text_center(f"Last move: ({y + 1},{x + 1})", 72, font=self.small_font)

        top = self.layout.header + self.layout.margin
        for y in range(self.config.board_size):
            for x in range(self.config.board_size):
                left = self.layout.margin + x * (self.layout.cell + self.layout.margin)
                rect_top = top + y * (self.layout.cell + self.layout.margin)
                rect = pygame.Rect(left, rect_top, self.layout.cell, self.layout.cell)
                pygame.draw.rect(self.screen, EMPTY_COLOR, rect, border_radius=10)
                pygame.draw.rect(self.screen, GRID_COLOR, rect, width=2, border_radius=10)
                column = state.board[:, y, x]
                occupied = np.flatnonzero(column != constants.EMPTY)
                if occupied.size:
                    top_piece = column[occupied[-1]]
                    color = RED_COLOR if top_piece == constants.RED else BLUE_COLOR
                    token_radius = min(
                        constants.CHESS_RADIUS,
                        max(10, (self.layout.cell - 16) // 2),
                    )
                    pygame.draw.circle(self.screen, color, rect.center, token_radius)

        message_box = pygame.Rect(10, self.layout.height - self.layout.footer + 10, self.layout.width - 20, 88)
        pygame.draw.rect(self.screen, (255, 255, 255), message_box, border_radius=10)
        pygame.draw.rect(self.screen, GRID_COLOR, message_box, width=2, border_radius=10)
        self._draw_text_center(message, self.layout.height - self.layout.footer + 35)
        self._draw_text_center("Click a column to drop. Esc returns to menu.", self.layout.height - 34, font=self.small_font)
        pygame.display.flip()

    def _click_to_action(self, position):
        board_top = self.layout.header + self.layout.margin
        x_pos, y_pos = position
        if y_pos < board_top:
            return None
        grid_y = (y_pos - board_top) // (self.layout.cell + self.layout.margin)
        grid_x = (x_pos - self.layout.margin) // (self.layout.cell + self.layout.margin)
        if not (0 <= grid_x < self.config.board_size and 0 <= grid_y < self.config.board_size):
            return None
        return self.game.coords_to_action(int(grid_y), int(grid_x))

    def _wait_for_human_action(self, state):
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    return None
                if event.type == pygame.MOUSEBUTTONDOWN:
                    action = self._click_to_action(event.pos)
                    if action is not None:
                        return action

    def _format_result(self, result, current_player):
        if result.invalid:
            opponent = "Blue" if current_player == constants.RED else "Red"
            return f"Illegal move. {opponent} wins."
        if result.winner == constants.RED:
            return "Red wins."
        if result.winner == constants.BLUE:
            return "Blue wins."
        if result.done:
            return "Draw."
        next_player = "Red" if current_player == constants.BLUE else "Blue"
        return f"{next_player} to move."

    def _play_game(self, mode: str, human_player: int | None, agents_by_player: dict[int, ModelAgent] | None = None):
        agents_by_player = agents_by_player or {}
        state = self.game.initial_state()
        message = "Red to move."
        while True:
            self._draw_board(state, message)
            if state.done:
                pygame.time.wait(1600)
                return

            current_player = state.current_player
            if mode == "PVP" or (mode == "PVA" and current_player == human_player):
                action = self._wait_for_human_action(state)
                if action is None:
                    return
            else:
                pygame.time.wait(350)
                action = agents_by_player[current_player].select_action(state.board, current_player)

            next_state, result = self.game.step(state, action)
            message = self._format_result(result, current_player)
            if result.done or not result.invalid:
                state = next_state


def run_app():
    app = ConnectNApp()
    try:
        app.run()
    finally:
        pygame.quit()
        sys.exit()
