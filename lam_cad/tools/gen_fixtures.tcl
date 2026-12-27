# OCCT DRAW script: STEP and IGES fixtures for the CadImport tests (run by gen_fixtures.sh).
# Every shape has a closed-form volume and area, which the tests check against.
pload MODELING DATAEXCHANGE XDE OCAF

# 10 x 20 x 30 box with a radius-3 hole through it: planes, a cylinder, circular trims.
box b 10 20 30
pcylinder c 3 40
ttranslate c 5 10 -5
bcut boxhole b c
newmodel
stepwrite a boxhole boxhole.step
param write.iges.brep.mode 0
brepiges boxhole boxhole_faces.igs
param write.iges.brep.mode 1
brepiges boxhole boxhole_brep.igs

# 10^3 cube with a radius-3 spherical cavity: BREP_WITH_VOIDS.
box vb 10 10 10
psphere vs 3
ttranslate vs 5 5 5
bcut void vb vs
newmodel
stepwrite a void void.step

# Radius-5 sphere as a rational B-spline surface.
psphere sp 5
nurbsconvert nsph sp
newmodel
stepwrite a nsph nsph.step

# Cone frustum (radii 4 and 2, height 6) written in inches.
param write.step.unit INCH
pcone inch 4 2 6
newmodel
stepwrite a inch inch.step
param write.step.unit MM

# Assembly: two placed 1 x 2 x 3 boxes and a radius-1.5 sphere.
box pa 1 2 3
copy pa pa2
ttranslate pa 10 0 0
trotate pa2 0 0 0 0 0 1 90
ttranslate pa2 -5 4 2
psphere pb2 1.5
ttranslate pb2 0 0 10
compound pa pa2 pb2 asm
XNewDoc D
XAddShape D asm 1
WriteStep D asm.step
exit
