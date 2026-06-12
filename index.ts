import {
    ColliderManager,
    Entity,
    EntityManager,
    GrabInteractableManager,
    Material,
    MaterialManager,
    MaterialProperty,
    MovementType,
    Networking,
    NewCubeMesh,
    NewCylinderMesh,
    Project,
    RenderableManager,
    RigidbodyManager,
    TransformManager,
    User,
} from "@adamasvr/sdk";
import { projectBundle } from "adamasvr:editor";
import { quat, vec3, vec4 } from "gl-matrix";

const COLUMNS = 7;
const ROWS = 6;
const PIECES_PER_PLAYER = 21;
const SCALE = 0.5;
const CELL_SIZE = 0.34 * SCALE;
const PIECE_RADIUS = 0.135 * SCALE;
const PIECE_THICKNESS = 0.07 * SCALE;
const BOARD_OFFSET_FROM_PLAYER: vec3 = [0, 1.2, 1.1];
const BOARD_DEPTH = 0.1 * SCALE;
const BOARD_BAR_THICKNESS = 0.07 * SCALE;
const PIECE_Z_OFFSET = -0.08 * SCALE;
const SNAP_RADIUS = 0.22 * SCALE;
const TRAY_OFFSET_X = 1.65 * SCALE;
const TRAY_OFFSET_Y = 0.75 * SCALE;
const PIECE_HOME_OFFSET_Y = 0.55 * SCALE;
const TRAY_SIZE: vec3 = [0.7 * SCALE, 0.08 * SCALE, 0.45 * SCALE];

type Player = 1 | 2;
type Cell = 0 | Player;

interface GameState {
    cells: Cell[];
    currentPlayer: Player;
    winner: Cell;
    moveCount: number;
}

interface Piece {
    key: string;
    entity: Entity;
    player: Player;
    played: boolean;
}

interface MoveRequest {
    pieceKey: string;
    player: Player;
    column: number;
}

interface BoardLayout {
    rotation: quat;
    boardToWorld(offset: vec3): vec3;
    worldToBoard(position: vec3): vec3;
    rotate(localRotation: quat): quat;
}

const emptyState = (): GameState => ({
    cells: Array<Cell>(COLUMNS * ROWS).fill(0),
    currentPlayer: 1,
    winner: 0,
    moveCount: 0,
});

const cellIndex = (column: number, row: number) => row * COLUMNS + column;
const columnX = (column: number) => (column - (COLUMNS - 1) / 2) * CELL_SIZE;
const rowY = (row: number) => (row - (ROWS - 1) / 2) * CELL_SIZE;
const playerColor = (player: Player): vec4 =>
    player === 1 ? [1, 0.12, 0.08, 1] : [1, 0.86, 0.08, 1];

Project.FromBundle(projectBundle).Launch(async () => {
    const layout = await createBoardLayout();
    const cubeMesh = await NewCubeMesh();
    const cylinderMesh = await NewCylinderMesh();
    const boardMaterial = await createMaterial([0.03, 0.22, 0.88, 1]);
    const socketMaterial = await createMaterial([0.02, 0.025, 0.04, 1]);
    const trayMaterial = await createMaterial([0.16, 0.16, 0.17, 1]);
    const winMaterial = await createMaterial([0.1, 1, 0.35, 1]);
    const pieceMaterials = new Map<Player, Material>([
        [1, await createMaterial(playerColor(1))],
        [2, await createMaterial(playerColor(2))],
    ]);

    const pieces = new Map<Entity, Piece>();
    const piecesByKey = new Map<string, Piece>();
    const originalPositions = new Map<Entity, vec3>();
    const state = Networking.NewVariable<GameState>(emptyState(), (nextState) => {
        void applyState(nextState);
    });

    let acceptingMove = false;
    let gameOver = false;
    let winningLine: Entity | undefined;

    const submitMove = Networking.NewFunction((request: MoveRequest) => {
        if (gameOver || acceptingMove) {
            return;
        }

        const piece = piecesByKey.get(request.pieceKey);
        if (!piece || piece.played || piece.player !== state.value.currentPlayer || piece.player !== request.player) {
            return;
        }

        const row = lowestOpenRow(state.value, request.column);
        if (row === undefined) {
            void returnPieceHome(piece);
            return;
        }

        acceptingMove = true;
        const nextState = cloneState(state.value);
        nextState.cells[cellIndex(request.column, row)] = piece.player;
        nextState.moveCount += 1;
        nextState.winner = findWinner(nextState.cells);
        nextState.currentPlayer = piece.player === 1 ? 2 : 1;
        state.value = nextState;
        void placePiece(piece, request.column, row).finally(() => {
            acceptingMove = false;
        });
    });

    await createBoard(layout, cubeMesh, cylinderMesh, boardMaterial, socketMaterial, trayMaterial);
    await createPiecePool(layout, cylinderMesh, pieceMaterials, pieces, piecesByKey, originalPositions, submitMove);

    async function createBoard(
        boardLayout: BoardLayout,
        cube: number,
        cylinder: number,
        boardMat: Material,
        socketMat: Material,
        trayMat: Material,
    ): Promise<void> {
        const boardWidth = COLUMNS * CELL_SIZE + BOARD_BAR_THICKNESS;
        const boardHeight = ROWS * CELL_SIZE + BOARD_BAR_THICKNESS;

        for (let edge = 0; edge <= COLUMNS; edge += 1) {
            const rail = await createRenderableEntity(
                `Stationary Board Vertical Rail ${edge + 1}`,
                cube,
                boardMat,
                boardLayout.boardToWorld([(edge - COLUMNS / 2) * CELL_SIZE, 0, 0]),
                [BOARD_BAR_THICKNESS, boardHeight, BOARD_DEPTH],
            );
            await TransformManager.SetWorldRotation(rail, boardLayout.rotation);
        }

        for (let edge = 0; edge <= ROWS; edge += 1) {
            const rail = await createRenderableEntity(
                `Stationary Board Horizontal Rail ${edge + 1}`,
                cube,
                boardMat,
                boardLayout.boardToWorld([0, (edge - ROWS / 2) * CELL_SIZE, 0]),
                [boardWidth, BOARD_BAR_THICKNESS, BOARD_DEPTH],
            );
            await TransformManager.SetWorldRotation(rail, boardLayout.rotation);
        }

        for (let column = 0; column < COLUMNS; column += 1) {
            for (let row = 0; row < ROWS; row += 1) {
                const socket = await createRenderableEntity(
                    `Board Socket ${column + 1}-${row + 1}`,
                    cylinder,
                    socketMat,
                    boardLayout.boardToWorld([columnX(column), rowY(row), -0.055 * SCALE]),
                    [PIECE_RADIUS * 1.12, 0.018 * SCALE, PIECE_RADIUS * 1.12],
                );
                await TransformManager.SetWorldRotation(socket, boardLayout.rotate(facingForwardRotation()));
            }
        }

        const redTray = await createRenderableEntity(
            "Red Piece Tray",
            cube,
            trayMat,
            boardLayout.boardToWorld([-TRAY_OFFSET_X, -TRAY_OFFSET_Y, 0]),
            TRAY_SIZE,
        );
        await TransformManager.SetWorldRotation(redTray, boardLayout.rotation);

        const yellowTray = await createRenderableEntity(
            "Yellow Piece Tray",
            cube,
            trayMat,
            boardLayout.boardToWorld([TRAY_OFFSET_X, -TRAY_OFFSET_Y, 0]),
            TRAY_SIZE,
        );
        await TransformManager.SetWorldRotation(yellowTray, boardLayout.rotation);
    }

    async function createPiecePool(
        boardLayout: BoardLayout,
        cylinder: number,
        materials: Map<Player, Material>,
        pieceMap: Map<Entity, Piece>,
        pieceKeyMap: Map<string, Piece>,
        homePositions: Map<Entity, vec3>,
        moveFunction: (request: MoveRequest) => void,
    ): Promise<void> {
        const setupTasks: Promise<void>[] = [];
        for (const player of [1, 2] as const) {
            const trayX = player === 1 ? -TRAY_OFFSET_X : TRAY_OFFSET_X;
            for (let index = 0; index < PIECES_PER_PLAYER; index += 1) {
                const stackColumn = index % 7;
                const stackRow = Math.floor(index / 7);
                const position = boardLayout.boardToWorld([
                    trayX + (stackColumn - 3) * PIECE_RADIUS * 1.15,
                    -PIECE_HOME_OFFSET_Y + stackRow * PIECE_RADIUS * 0.95,
                    -0.02 * SCALE,
                ]);
                setupTasks.push(createGrabblePiece(boardLayout, player, index, cylinder, materials.get(player)!, position, pieceMap, pieceKeyMap, homePositions, moveFunction));
            }
        }
        await Promise.all(setupTasks);
    }

    async function createGrabblePiece(
        boardLayout: BoardLayout,
        player: Player,
        index: number,
        cylinder: number,
        material: Material,
        position: vec3,
        pieceMap: Map<Entity, Piece>,
        pieceKeyMap: Map<string, Piece>,
        homePositions: Map<Entity, vec3>,
        moveFunction: (request: MoveRequest) => void,
    ): Promise<void> {
        const key = `p${player}-${index}`;
        const entity = await createRenderableEntity(
            `Player ${player} Grabble Piece ${index + 1}`,
            cylinder,
            material,
            position,
            [PIECE_RADIUS, PIECE_THICKNESS, PIECE_RADIUS],
        );
        await TransformManager.SetWorldRotation(entity, boardLayout.rotate(facingForwardRotation()));
        await ColliderManager.CreateSphere(entity);
        await RigidbodyManager.Create(entity);
        await RigidbodyManager.SetUseGravity(entity, false);
        await RigidbodyManager.SetIsKinematic(entity, false);
        await RigidbodyManager.SetMass(entity, 0.35);
        await RigidbodyManager.SetLinearDamping(entity, 8);
        await RigidbodyManager.SetAngularDamping(entity, 8);
        await Networking.MakeNetworkTransform(entity);
        await GrabInteractableManager.Create(entity);
        await GrabInteractableManager.SetTrackPosition(entity, true);
        await GrabInteractableManager.SetTrackRotation(entity, true);
        await GrabInteractableManager.SetMovementType(entity, MovementType.Kinematic);
        await GrabInteractableManager.SetDynamicAttach(entity, true);
        await GrabInteractableManager.SetThrowOnDetach(entity, false);
        await makeNetworkGrabbleIfAvailable(entity);
        await GrabInteractableManager.AddSelectExitedCallback(entity, (interactableEntity) => {
            void handlePieceRelease(interactableEntity, moveFunction);
        });

        const piece: Piece = { key, entity, player, played: false };
        pieceMap.set(entity, piece);
        pieceKeyMap.set(key, piece);
        homePositions.set(entity, position);
    }

    async function handlePieceRelease(entity: Entity, moveFunction: (request: MoveRequest) => void): Promise<void> {
        const piece = pieces.get(entity);
        if (!piece || piece.played || gameOver) {
            return;
        }

        const position = await TransformManager.GetWorldPosition(entity);
        const column = nearestColumn(position);
        if (column === undefined || piece.player !== state.value.currentPlayer) {
            await returnPieceHome(piece);
            return;
        }

        moveFunction({ pieceKey: piece.key, player: piece.player, column });
    }

    async function placePiece(piece: Piece, column: number, row: number): Promise<void> {
        piece.played = true;
        await GrabInteractableManager.SetEnabled(piece.entity, false);
        await RigidbodyManager.SetIsKinematic(piece.entity, true);
        await Promise.all([
            TransformManager.SetWorldPosition(piece.entity, layout.boardToWorld([columnX(column), rowY(row), PIECE_Z_OFFSET])),
            TransformManager.SetWorldRotation(piece.entity, layout.rotate(facingForwardRotation())),
        ]);
        await Networking.SyncLocalTransform(piece.entity);
    }

    async function returnPieceHome(piece: Piece): Promise<void> {
        const home = originalPositions.get(piece.entity);
        if (!home) {
            return;
        }
        await Promise.all([
            TransformManager.SetWorldPosition(piece.entity, home),
            TransformManager.SetWorldRotation(piece.entity, layout.rotate(facingForwardRotation())),
        ]);
        await Networking.SyncLocalTransform(piece.entity);
    }

    async function applyState(nextState: GameState): Promise<void> {
        gameOver = nextState.winner !== 0 || nextState.moveCount >= COLUMNS * ROWS;
        if (gameOver) {
            await Promise.all(Array.from(pieces.values()).map((piece) => GrabInteractableManager.SetEnabled(piece.entity, false)));
        }

        const winningCells = nextState.winner === 0 ? undefined : getWinningCells(nextState.cells);
        if (winningCells && !winningLine) {
            const [start, end] = [winningCells[0], winningCells[winningCells.length - 1]];
            const startColumn = start % COLUMNS;
            const startRow = Math.floor(start / COLUMNS);
            const endColumn = end % COLUMNS;
            const endRow = Math.floor(end / COLUMNS);
            winningLine = await createRenderableEntity("Winning Line", cubeMesh, winMaterial,
                layout.boardToWorld([
                    (columnX(startColumn) + columnX(endColumn)) / 2,
                    (rowY(startRow) + rowY(endRow)) / 2,
                    PIECE_Z_OFFSET - 0.08 * SCALE,
                ]),
                [lineLength(startColumn, startRow, endColumn, endRow), 0.045 * SCALE, 0.035 * SCALE],
            );
            await TransformManager.SetWorldRotation(winningLine, layout.rotate(lineRotation(startColumn, startRow, endColumn, endRow)));
            await Networking.MakeNetworkTransform(winningLine);
            await Networking.SyncLocalTransform(winningLine);
        }
    }

    function nearestColumn(position: vec3): number | undefined {
        const boardPosition = layout.worldToBoard(position);
        let bestColumn = 0;
        let bestDistance = Number.POSITIVE_INFINITY;
        for (let column = 0; column < COLUMNS; column += 1) {
            const distance = Math.abs(boardPosition[0] - columnX(column));
            if (distance < bestDistance) {
                bestDistance = distance;
                bestColumn = column;
            }
        }

        const boardTop = rowY(ROWS - 1) + CELL_SIZE * 0.8;
        const boardBottom = rowY(0) - CELL_SIZE * 0.8;
        if (bestDistance > SNAP_RADIUS || boardPosition[1] < boardBottom || boardPosition[1] > boardTop) {
            return undefined;
        }

        return lowestOpenRow(state.value, bestColumn) === undefined ? undefined : bestColumn;
    }
});

async function createRenderableEntity(
    name: string,
    mesh: number,
    material: Material,
    position: vec3,
    scale: vec3,
): Promise<Entity> {
    const entity = await EntityManager.Create(name);
    await RenderableManager.Create(entity);
    await Promise.all([
        RenderableManager.SetMesh(entity, mesh),
        RenderableManager.SetMaterial(entity, material),
        TransformManager.SetWorldPosition(entity, position),
        TransformManager.SetLocalScale(entity, scale),
    ]);
    return entity;
}

async function createMaterial(color: vec4): Promise<Material> {
    const material = await MaterialManager.Create();
    await MaterialManager.SetColor(material, MaterialProperty.BaseColor, color);
    return material;
}

async function createBoardLayout(): Promise<BoardLayout> {
    const localUser = await User.GetLocalUser();
    const [userPosition, userRotation] = await Promise.all([
        localUser.GetUserWorldPosition(),
        localUser.GetUserWorldRotation(),
    ]);

    const forward = vec3.transformQuat(vec3.create(), [0, 0, -1], userRotation);
    forward[1] = 0;
    if (vec3.squaredLength(forward) < 0.0001) {
        vec3.set(forward, 0, 0, -1);
    } else {
        vec3.normalize(forward, forward);
    }

    const yawDegrees = Math.atan2(forward[0], forward[2]) * (180 / Math.PI);
    const rotation = quat.create();
    quat.fromEuler(rotation, 0, yawDegrees, 0);
    const inverseRotation = quat.invert(quat.create(), rotation);
    const boardCenter = vec3.add(
        vec3.create(),
        userPosition,
        vec3.transformQuat(vec3.create(), BOARD_OFFSET_FROM_PLAYER, rotation),
    );

    return {
        rotation,
        boardToWorld(offset: vec3): vec3 {
            return vec3.add(vec3.create(), boardCenter, vec3.transformQuat(vec3.create(), offset, rotation));
        },
        worldToBoard(position: vec3): vec3 {
            const relative = vec3.subtract(vec3.create(), position, boardCenter);
            return vec3.transformQuat(relative, relative, inverseRotation);
        },
        rotate(localRotation: quat): quat {
            return quat.multiply(quat.create(), rotation, localRotation);
        },
    };
}

async function makeNetworkGrabbleIfAvailable(entity: Entity): Promise<void> {
    if (await Networking.IsLocalMode()) {
        return;
    }
    await GrabInteractableManager.MakeNetworkGrabble(entity);
}

function cloneState(state: GameState): GameState {
    return {
        cells: [...state.cells],
        currentPlayer: state.currentPlayer,
        winner: state.winner,
        moveCount: state.moveCount,
    };
}

function lowestOpenRow(state: GameState, column: number): number | undefined {
    if (column < 0 || column >= COLUMNS) {
        return undefined;
    }
    for (let row = 0; row < ROWS; row += 1) {
        if (state.cells[cellIndex(column, row)] === 0) {
            return row;
        }
    }
    return undefined;
}

function findWinner(cells: Cell[]): Cell {
    return getWinningCells(cells)?.map((index) => cells[index])[0] ?? 0;
}

function getWinningCells(cells: Cell[]): number[] | undefined {
    const directions = [
        [1, 0],
        [0, 1],
        [1, 1],
        [1, -1],
    ] as const;

    for (let column = 0; column < COLUMNS; column += 1) {
        for (let row = 0; row < ROWS; row += 1) {
            const player = cells[cellIndex(column, row)];
            if (player === 0) {
                continue;
            }

            for (const [dx, dy] of directions) {
                const line: number[] = [];
                for (let offset = 0; offset < 4; offset += 1) {
                    const checkColumn = column + dx * offset;
                    const checkRow = row + dy * offset;
                    if (
                        checkColumn < 0 ||
                        checkColumn >= COLUMNS ||
                        checkRow < 0 ||
                        checkRow >= ROWS ||
                        cells[cellIndex(checkColumn, checkRow)] !== player
                    ) {
                        break;
                    }
                    line.push(cellIndex(checkColumn, checkRow));
                }
                if (line.length === 4) {
                    return line;
                }
            }
        }
    }

    return undefined;
}

function facingForwardRotation(): quat {
    const rotation = quat.create();
    quat.fromEuler(rotation, 90, 0, 0);
    return rotation;
}

function lineLength(startColumn: number, startRow: number, endColumn: number, endRow: number): number {
    const dx = (endColumn - startColumn) * CELL_SIZE;
    const dy = (endRow - startRow) * CELL_SIZE;
    return Math.hypot(dx, dy) + PIECE_RADIUS * 2;
}

function lineRotation(startColumn: number, startRow: number, endColumn: number, endRow: number): quat {
    const angle = Math.atan2(endRow - startRow, endColumn - startColumn) * (180 / Math.PI);
    const rotation = quat.create();
    quat.fromEuler(rotation, 0, 0, angle);
    return rotation;
}
