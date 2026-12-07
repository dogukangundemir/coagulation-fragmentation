# CF-A explanation figures

Four 16:9 figures that explain the CF-A model from zero: what a single feature
and a paired feature are, what the architecture is, how one step uses the
neighbours, and where the parameters are. Audience: a professor or
students new to the topic. Nothing smaller than 14 pt anywhere, so the
figures stay readable from the back of a room.

Rebuild everything with one command (CPU only, no GPU touched):

    python make.py

Parameter counts are computed live from the model definition (CFNet in
this repository; override with `--cf-repo`). Each figure is saved as a 200 dpi PNG and a
PDF, after an automatic check that no text overlaps any other text,
line, arrow or marker and that nothing is cut off at an edge.

Colours mean the same thing in all four figures (Okabe-Ito palette):
blue = single features (c1), orange = paired features (c2), green = merge, vermillion =
split, dark grey = wall, light grey = free cell.

## fig1_single_paired - what the features are

What it shows, in plain words: a single feature is one blue
Lego brick; a paired feature is two of them snapped together (an orange
double brick). Merging turns 2 single features into 1 paired feature, splitting turns 1 paired feature
back into 2 single features. A cell holds real-number amounts (6.0 single features is
fine), in 16 separate channels. The worked example is drawn in bricks and walks one cell
through one step with m = 1.0 merged and s = 0.5 split: before 6 blue
single feature bricks + 1 orange double brick, after 5 blue + 1.5 orange, so
c1 goes from 6.0 to 5.0 and c2 from 1.0 to 1.5, and the mass c1 + 2 c2
is 8.0 before and 8.0 after. The example numbers are illustrative; the
update rules (c1 <- c1 - 2m + 2s, c2 <- c2 + m - s, m = 0.5 c1
sigmoid, s = c2 sigmoid) are the model's real equations.

Say aloud: "Two small bricks can snap into one double brick and come
apart again - and no matter how much snapping happens, the total amount
of plastic never changes."

## fig2_architecture - the whole model, left to right

What it shows, in plain words: the maze comes in as three 30 x 30 maps
(walkable, start, goal). An encoder (a 3x3 convolution) gives every free
cell a starting amount of single features; walls get nothing; paired features start at
zero. The input maze and the output path are real data: test maze index 0,
the first Maze-hard test maze the trained model solves, with the path
it predicts at T = 192. Then one step is repeated over and over with
the same weights: a rate network of two stacked cross-shaped layers
sets the merge and split speeds - one layer looks at the 4 direct
neighbours of a cell, and a step stacks two layers, so it sees
free-cell routes of up to 2 cells, including diagonal cells reached
through a free neighbour; walls block the route - and the reaction
moves amounts between single features and paired features. The step runs 96 times in
training and 192 times at test (192 was picked on validation mazes).
Finally a readout (a 1x1 convolution) turns each cell's two amounts
into one path probability; 0.5 or more means the cell is on the path.
Parameter counts per block: encoder 448, rate network 9,696, readout
33, total 10,177.

Say aloud: "Read the maze once, then repeat one tiny local step almost
two hundred times - that is the whole model."

## fig3_one_step_neighbours - one step up close

What it shows, in plain words: one step drawn as two stacked
cross-shaped layers. One layer looks at the 4 direct neighbours of a
cell; a step stacks two layers, so it sees free-cell routes of up to 2
cells, including diagonal cells reached through a free neighbour, and
a wall blocks the route. The neighbours only change how fast the cell
merges (m) and splits (s); no single feature or paired feature ever crosses a cell
border. On the right, a schematic corridor shows how far information
can travel: one step reaches 2 cells, two steps 4, three steps 6 -
already around a corner. The corridor is a hand-drawn schematic, not a
model rollout.

Say aloud: "Nothing ever moves between cells - neighbours only turn
the knobs, and that is exactly why the step must repeat so many times
to cross a maze."

## fig4_parameters - where the 10,177 numbers live

What it shows, in plain words: a bar, drawn to true scale, splitting the
10,177 parameters by module: encoder 448 (all on), rate network layer 1
5,056 (2,816 on + 2,240 off), layer 2 4,640 (2,592 on + 2,048 off),
readout 33 (all on). The cross shape switches off the 4 diagonal weights
of every 3x3 filter in the rate network (5 of 9 kept); the encoder is
not masked and keeps all 9. In total 5,889 weights are switched on and
4,288 are off, and the off ones never train. The panel also shows the
training settings: 16 channels per cell, 96 training steps, 192 test
steps, 9,000 epochs, batch 32, learning rate 0.001 (Adam), 900 / 100 /
1,000 training / validation / test mazes, one random seed.

Say aloud: "The model has only about six thousand live weights - the
cross shape quietly switches off the rest before training even starts."
