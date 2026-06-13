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
    NewSphereMesh,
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
const SCALE = 0.5;
const CELL_SIZE = 0.34 * SCALE;
const PIECE_RADIUS = 0.135 * SCALE;
const PIECE_THICKNESS = 0.07 * SCALE;
const BOARD_OFFSET_FROM_PLAYER: vec3 = [0, 0.95, 1.1];
const BOARD_DEPTH = 0.1 * SCALE;
const BOARD_BAR_THICKNESS = 0.07 * SCALE;
const PIECE_Z_OFFSET = -0.08 * SCALE;
const SNAP_RADIUS = 0.22 * SCALE;
const JAR_OFFSET_X = 2.5 * SCALE;
const JAR_OFFSET_Y = 0.45 * SCALE;
const JAR_SIZE: vec3 = [0.28 * SCALE, 0.42 * SCALE, 0.28 * SCALE];
const JAR_SPAWN_OFFSET: vec3 = [0, 0.34 * SCALE, -0.12 * SCALE];
const JAR_EFFECT_COUNT = 8;
const JAR_EFFECT_RADIUS = 0.32 * SCALE;
const JAR_EFFECT_CENTER_Y = 0.82 * SCALE;
const JAR_EFFECT_PARTICLE_SIZE = 0.09 * SCALE;
const JAR_EFFECT_DEPTH = 0.18 * SCALE;
const JAR_EFFECT_SPEED = 1.6;
const RESET_BUTTON_Y = -(ROWS * CELL_SIZE + BOARD_BAR_THICKNESS) / 2 - 0.2 * SCALE;
const RESET_BUTTON_SIZE: vec3 = [0.32 * SCALE, 0.1 * SCALE, 0.24 * SCALE];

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

interface SpawnRequest {
    key: string;
    player: Player;
}

interface JarEffectParticle {
    entity: Entity;
    baseAngle: number;
}

interface SharedBoardLayout {
    center: [number, number, number];
    yawDegrees: number;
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

Project.FromBundle(projectBundle).Launch(async (_sceneGraph, project) => {
    const localUser = await User.GetLocalUser();
    let resolveSharedLayout!: (layout: SharedBoardLayout) => void;
    const sharedLayoutReady = new Promise<SharedBoardLayout>((resolve) => {
        resolveSharedLayout = resolve;
    });
    const sharedLayout = Networking.NewVariable<SharedBoardLayout | null>(null, (nextLayout) => {
        if (nextLayout) {
            resolveSharedLayout(nextLayout);
        }
    });

    if (await Networking.IsMasterClient()) {
        sharedLayout.value = await captureBoardLayout(localUser);
        resolveSharedLayout(sharedLayout.value);
    } else if (sharedLayout.value) {
        resolveSharedLayout(sharedLayout.value);
    }

    const layout = createBoardLayout(await sharedLayoutReady);
    const localHandEntities = new Set<Entity>(await Promise.all([
        localUser.GetLeftHandEntity(),
        localUser.GetRightHandEntity(),
    ]));
    const cubeMesh = await NewCubeMesh();
    const cylinderMesh = await NewCylinderMesh();
    const sphereMesh = await NewSphereMesh();
    const boardMaterial = await createMaterial([0.03, 0.22, 0.88, 1]);
    const socketMaterial = await createMaterial([0.02, 0.025, 0.04, 1]);
    const winMaterial = await createMaterial([0.1, 1, 0.35, 1]);
    const resetMaterial = await createMaterial([0.9, 0.03, 0.05, 1]);
    const pieceMaterials = new Map<Player, Material>([
        [1, await createMaterial(playerColor(1))],
        [2, await createMaterial(playerColor(2))],
    ]);
    const jarEffectMaterials = new Map<Player, Material>([
        [1, await createGlowMaterial(playerColor(1))],
        [2, await createGlowMaterial(playerColor(2))],
    ]);

    const pieces = new Map<Entity, Piece>();
    const piecesByKey = new Map<string, Piece>();
    const spawningPlayers = new Set<Player>();
    const jarTurnEffects = new Map<Player, JarEffectParticle[]>();
    const localClientId = await Networking.GetClientId();
    let localSpawnSequence = 0;
    const state = Networking.NewVariable<GameState>(emptyState(), (nextState) => {
        void applyState(nextState).catch((error) => {
            console.error("Failed to apply Connect 4 state", error);
        });
    });

    let acceptingMove = false;
    let gameOver = false;
    let winningLine: Entity | undefined;
    let creatingWinningLine = false;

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
            void destroyPiece(piece);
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

    const requestReset = Networking.NewFunction(() => {
        void resetGame();
    });

    const requestSpawnPiece = Networking.NewFunction((request: SpawnRequest) => {
        void spawnPiece(request);
    });

    const requestDiscardPiece = Networking.NewFunction((pieceKey: string) => {
        const piece = piecesByKey.get(pieceKey);
        if (piece) {
            void destroyPiece(piece);
        }
    });

    await createBoard(layout, cubeMesh, cylinderMesh, boardMaterial, socketMaterial);
    await createPieceJars(layout, sphereMesh, cylinderMesh, pieceMaterials, jarEffectMaterials, requestSpawnPiece);
    await createResetButton(layout, cubeMesh, resetMaterial, requestReset);
    await updateJarTurnEffects(state.value);

    let effectTime = 0;
    project.ScheduleUpdate(async (timestep) => {
        effectTime += timestep / 1000;
        if (gameOver) {
            return;
        }
        try {
            await animateJarTurnEffect(state.value.currentPlayer, effectTime);
        } catch (error) {
            console.error("Failed to animate jar turn effect", error);
        }
    });

    async function createBoard(
        boardLayout: BoardLayout,
        cube: number,
        cylinder: number,
        boardMat: Material,
        socketMat: Material,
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

    }

    async function createResetButton(
        boardLayout: BoardLayout,
        cube: number,
        material: Material,
        onReset: () => void,
    ): Promise<void> {
        const button = await createRenderableEntity(
            "Reset Button",
            cube,
            material,
            boardLayout.boardToWorld([0, RESET_BUTTON_Y, -0.08 * SCALE]),
            RESET_BUTTON_SIZE,
        );
        await TransformManager.SetWorldRotation(button, boardLayout.rotation);
        await ColliderManager.CreateBox(button);
        await RigidbodyManager.Create(button);
        await RigidbodyManager.SetUseGravity(button, false);
        await RigidbodyManager.SetIsKinematic(button, true);
        await GrabInteractableManager.Create(button);
        await GrabInteractableManager.SetTrackPosition(button, false);
        await GrabInteractableManager.SetTrackRotation(button, false);
        await GrabInteractableManager.SetMovementType(button, MovementType.Kinematic);
        await GrabInteractableManager.SetDynamicAttach(button, false);
        await GrabInteractableManager.SetThrowOnDetach(button, false);
        await GrabInteractableManager.SetAllowHoverActivate(button, true);
        await GrabInteractableManager.AddSelectEnteredCallback(button, (interactableEntity, interactorEntity) => {
            if (!localHandEntities.has(interactorEntity)) {
                return;
            }
            void GrabInteractableManager.CancelSelect(interactableEntity);
        });
        await GrabInteractableManager.AddActivatedCallback(button, (_interactableEntity, interactorEntity) => {
            if (localHandEntities.has(interactorEntity)) {
                onReset();
            }
        });
    }

    async function createPieceJars(
        boardLayout: BoardLayout,
        effectMesh: number,
        cylinder: number,
        materials: Map<Player, Material>,
        effectMaterials: Map<Player, Material>,
        spawnFunction: (request: SpawnRequest) => void,
    ): Promise<void> {
        for (const player of [1, 2] as const) {
            const jarX = player === 1 ? -JAR_OFFSET_X : JAR_OFFSET_X;
            const jar = await createRenderableEntity(
                `${player === 1 ? "Red" : "Yellow"} Piece Jar`,
                cylinder,
                materials.get(player)!,
                boardLayout.boardToWorld([jarX, -JAR_OFFSET_Y, 0]),
                JAR_SIZE,
            );
            await TransformManager.SetWorldRotation(jar, boardLayout.rotation);
            await ColliderManager.CreateCapsule(jar);
            await RigidbodyManager.Create(jar);
            await RigidbodyManager.SetUseGravity(jar, false);
            await RigidbodyManager.SetIsKinematic(jar, true);
            await GrabInteractableManager.Create(jar);
            await GrabInteractableManager.SetTrackPosition(jar, false);
            await GrabInteractableManager.SetTrackRotation(jar, false);
            await GrabInteractableManager.SetMovementType(jar, MovementType.Kinematic);
            await GrabInteractableManager.SetDynamicAttach(jar, false);
            await GrabInteractableManager.SetThrowOnDetach(jar, false);
            await GrabInteractableManager.SetAllowHoverActivate(jar, true);
            await GrabInteractableManager.AddSelectEnteredCallback(jar, (interactableEntity, interactorEntity) => {
                if (!localHandEntities.has(interactorEntity)) {
                    return;
                }
                void GrabInteractableManager.CancelSelect(interactableEntity);
            });
            await GrabInteractableManager.AddActivatedCallback(jar, (_interactableEntity, interactorEntity) => {
                if (!localHandEntities.has(interactorEntity)) {
                    return;
                }
                if (gameOver || acceptingMove || state.value.currentPlayer !== player || spawningPlayers.has(player) || hasLoosePiece(player)) {
                    return;
                }
                localSpawnSequence += 1;
                spawnFunction({ key: `${localClientId}-${localSpawnSequence}`, player });
            });

            jarTurnEffects.set(
                player,
                await createJarTurnEffect(boardLayout, effectMesh, effectMaterials.get(player)!, jarX),
            );
        }
    }

    async function createJarTurnEffect(
        boardLayout: BoardLayout,
        effectMesh: number,
        material: Material,
        jarX: number,
    ): Promise<JarEffectParticle[]> {
        const effects: JarEffectParticle[] = [];
        for (let index = 0; index < JAR_EFFECT_COUNT; index += 1) {
            const baseAngle = (index / JAR_EFFECT_COUNT) * Math.PI * 2;
            const effect = await createRenderableEntity(
                `Jar Turn Effect ${jarX < 0 ? "Red" : "Yellow"} ${index + 1}`,
                effectMesh,
                material,
                boardLayout.boardToWorld([
                    jarX + Math.cos(baseAngle) * JAR_EFFECT_RADIUS,
                    -JAR_OFFSET_Y + JAR_EFFECT_CENTER_Y + Math.sin(baseAngle) * JAR_EFFECT_RADIUS,
                    JAR_EFFECT_DEPTH,
                ]),
                [JAR_EFFECT_PARTICLE_SIZE, JAR_EFFECT_PARTICLE_SIZE, JAR_EFFECT_PARTICLE_SIZE],
            );
            await EntityManager.SetActive(effect, false);
            effects.push({ entity: effect, baseAngle });
        }
        return effects;
    }

    async function spawnPiece(request: SpawnRequest): Promise<void> {
        if (
            gameOver ||
            state.value.currentPlayer !== request.player ||
            piecesByKey.has(request.key) ||
            spawningPlayers.has(request.player) ||
            hasLoosePiece(request.player)
        ) {
            return;
        }

        spawningPlayers.add(request.player);
        const jarX = request.player === 1 ? -JAR_OFFSET_X : JAR_OFFSET_X;
        const position = layout.boardToWorld([
            jarX + JAR_SPAWN_OFFSET[0],
            -JAR_OFFSET_Y + JAR_SPAWN_OFFSET[1],
            JAR_SPAWN_OFFSET[2],
        ]);
        try {
            await createGrabblePiece(
                layout,
                request.player,
                request.key,
                cylinderMesh,
                pieceMaterials.get(request.player)!,
                position,
                submitMove,
            );
        } finally {
            spawningPlayers.delete(request.player);
        }
    }

    function hasLoosePiece(player: Player): boolean {
        return Array.from(pieces.values()).some((piece) => piece.player === player && !piece.played);
    }

    async function createGrabblePiece(
        boardLayout: BoardLayout,
        player: Player,
        key: string,
        cylinder: number,
        material: Material,
        position: vec3,
        moveFunction: (request: MoveRequest) => void,
    ): Promise<void> {
        const entity = await createRenderableEntity(
            `Player ${player} Spawned Piece ${key}`,
            cylinder,
            material,
            position,
            [PIECE_RADIUS, PIECE_THICKNESS, PIECE_RADIUS],
        );
        await TransformManager.SetWorldRotation(entity, boardLayout.rotate(facingForwardRotation()));
        await ColliderManager.CreateSphere(entity);
        await RigidbodyManager.Create(entity);
        await RigidbodyManager.SetUseGravity(entity, false);
        await RigidbodyManager.SetIsKinematic(entity, true);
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
        await GrabInteractableManager.AddSelectExitedCallback(entity, (interactableEntity, interactorEntity) => {
            if (localHandEntities.has(interactorEntity)) {
                void handlePieceRelease(interactableEntity, moveFunction);
            }
        });

        const piece: Piece = { key, entity, player, played: false };
        pieces.set(entity, piece);
        piecesByKey.set(key, piece);
    }

    async function handlePieceRelease(entity: Entity, moveFunction: (request: MoveRequest) => void): Promise<void> {
        const piece = pieces.get(entity);
        if (!piece || piece.played || gameOver || acceptingMove) {
            return;
        }

        const position = await TransformManager.GetWorldPosition(entity);
        const column = nearestColumn(position);
        if (column === undefined || piece.player !== state.value.currentPlayer) {
            requestDiscardPiece(piece.key);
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
    }

    async function resetGame(): Promise<void> {
        if (acceptingMove) {
            return;
        }

        acceptingMove = true;
        gameOver = false;
        spawningPlayers.clear();
        const lineToDestroy = winningLine;
        winningLine = undefined;
        creatingWinningLine = false;
        state.value = emptyState();

        try {
            if (lineToDestroy !== undefined) {
                await EntityManager.Destroy(lineToDestroy);
            }

            await Promise.all(Array.from(pieces.values()).map((piece) => destroyPiece(piece)));
        } finally {
            acceptingMove = false;
        }
    }

    async function destroyPiece(piece: Piece): Promise<void> {
        pieces.delete(piece.entity);
        piecesByKey.delete(piece.key);
        await GrabInteractableManager.CancelSelect(piece.entity);
        await EntityManager.Destroy(piece.entity);
    }

    async function applyState(nextState: GameState): Promise<void> {
        gameOver = nextState.winner !== 0 || nextState.moveCount >= COLUMNS * ROWS;
        await updateJarTurnEffects(nextState);

        const winningCells = nextState.winner === 0 ? undefined : getWinningCells(nextState.cells);
        if (winningCells && !winningLine && !creatingWinningLine) {
            creatingWinningLine = true;
            const [start, end] = [winningCells[0], winningCells[winningCells.length - 1]];
            const startColumn = start % COLUMNS;
            const startRow = Math.floor(start / COLUMNS);
            const endColumn = end % COLUMNS;
            const endRow = Math.floor(end / COLUMNS);
            try {
                const line = await createRenderableEntity("Winning Line", cubeMesh, winMaterial,
                    layout.boardToWorld([
                        (columnX(startColumn) + columnX(endColumn)) / 2,
                        (rowY(startRow) + rowY(endRow)) / 2,
                        PIECE_Z_OFFSET - 0.08 * SCALE,
                    ]),
                    [lineLength(startColumn, startRow, endColumn, endRow), 0.045 * SCALE, 0.035 * SCALE],
                );
                await TransformManager.SetWorldRotation(line, layout.rotate(lineRotation(startColumn, startRow, endColumn, endRow)));
                winningLine = line;
            } finally {
                creatingWinningLine = false;
            }
        }
    }

    async function updateJarTurnEffects(nextState: GameState): Promise<void> {
        const finished = nextState.winner !== 0 || nextState.moveCount >= COLUMNS * ROWS;
        await Promise.all(
            ([1, 2] as const).flatMap((player) =>
                (jarTurnEffects.get(player) ?? []).map((particle) =>
                    EntityManager.SetActive(particle.entity, !finished && nextState.currentPlayer === player),
                ),
            ),
        );
    }

    async function animateJarTurnEffect(player: Player, time: number): Promise<void> {
        const jarX = player === 1 ? -JAR_OFFSET_X : JAR_OFFSET_X;
        const particles = jarTurnEffects.get(player) ?? [];
        await Promise.all(
            particles.flatMap((particle, index) => {
                const angle = particle.baseAngle + time * JAR_EFFECT_SPEED;
                const pulse = 1 + Math.sin(time * 3 + index * 0.7) * 0.18;
                const radius = JAR_EFFECT_RADIUS * pulse;
                const particleSize = JAR_EFFECT_PARTICLE_SIZE * (1 + Math.sin(time * 4 + index) * 0.22);
                return [
                    TransformManager.SetWorldPosition(
                        particle.entity,
                        layout.boardToWorld([
                            jarX + Math.cos(angle) * radius,
                            -JAR_OFFSET_Y + JAR_EFFECT_CENTER_Y + Math.sin(angle) * radius,
                            JAR_EFFECT_DEPTH + Math.sin(angle * 2) * 0.08 * SCALE,
                        ]),
                    ),
                    TransformManager.SetLocalScale(particle.entity, [particleSize, particleSize, particleSize]),
                ];
            }),
        );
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

async function createGlowMaterial(color: vec4): Promise<Material> {
    const material = await createMaterial(color);
    await MaterialManager.SetColor(material, MaterialProperty.Emission, [
        color[0] * 4,
        color[1] * 4,
        color[2] * 4,
        color[3],
    ]);
    return material;
}

async function captureBoardLayout(localUser: User): Promise<SharedBoardLayout> {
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
    const boardCenter = vec3.add(
        vec3.create(),
        userPosition,
        vec3.transformQuat(vec3.create(), BOARD_OFFSET_FROM_PLAYER, rotation),
    );

    return {
        center: [boardCenter[0], boardCenter[1], boardCenter[2]],
        yawDegrees,
    };
}

function createBoardLayout(sharedLayout: SharedBoardLayout): BoardLayout {
    const rotation = quat.create();
    quat.fromEuler(rotation, 0, sharedLayout.yawDegrees, 0);
    const inverseRotation = quat.invert(quat.create(), rotation);
    const boardCenter = vec3.fromValues(...sharedLayout.center);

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
