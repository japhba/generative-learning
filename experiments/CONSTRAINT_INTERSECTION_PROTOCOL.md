# Practice at the intersection of two learned constraints

29 November 2026, 22:10 GMT. Theory and pilot plan, before sampling.

The previous ring model has one shallow weight whose transformed phase predicts the deep rotation. Test a teacher where two independently sloped affine lines constrain a two-dimensional displacement. Each line leaves a continuum of admissible displacements. Their slopes and offsets must both be learned. The deep target can deviate from their intersection. Short and long strings use the same two unknown rendering templates. Only the long route displaces a shared intermediate cause relative to the root.

The two right measurements have a shared random polarity. Their signed difference identifies one rendering template in expectation. Their corrected midpoint and two independent left measurements provide noisy evidence for the hidden root. The physical overlap of these two root likelihoods decays as a Gaussian in their disparity. Release a local deep displacement update when the trial improves the two shallow residuals. With fixed shallow weights and matched upper reader and writer, an accepted own move strictly decreases the squared constraint error by convexity. In the tails, own proposals retain finite expected activity while fresh teacher activity is exponentially suppressed. With inaccurate shallow constraints the drift can lead to the wrong vertex. Breaking the common polarity should erase the template signal in self-generated data.

Use two initially independent upper circuits as the first candidate. Count every word including short routes and rejected trials. Test finite noisy Watching, continuing shallow learning, a fresh IID teacher, a twin that practices independently on the same watched sample, an exactly KL-matched reflected source, both reciprocal freezes, classic wake–sleep, and controls for the slopes, reward, depth and empirical reconstruction. Evaluate full forward population KL, conditional hidden-root KL, and exact differences to both Bayesian predictions conditioned only on Watching. Every arm uses the same units and route frequencies. Keep paired worlds, failures, and learning curves. Use pilot seed 82101 for design choices, then fix horizons, primary comparisons and independent confirmation seeds before running them.

22:14 GMT. In the first pilot (hidden transition variance 1/3, sensory variance 2/3 per view), independently initialized circuits beat fresh teacher, a reflected donor, and the freezes after sufficient practice. Twin led early, then fell behind at the longer forks. Normalized classic wake–sleep was better. Its exact inferred transition equals the current reader displacement plus the fraction of total disparity variance attributable to the hidden transition times the sensory innovation. In particular, when the intermediate moves nearly rigidly with the root, complete-data wake credit can be small even with the recognition activity normalized. The Practice learner uses the calibrated sensory midpoint and rereads the root. Test physical transition variances 1/32 and 1/96, holding the other noise sources fixed, on the same pilot panel with 128 watched words. Compare constant and decreasing-rate normalized classic wake, a wake-only arm, and the unattenuated teacher update using the same learned verdict. Keep the initial result and a more efficient direct estimator. A win produced solely by changing the rate of classic learning will be distinguished from the own-versus-fresh comparison under the identical learner.

22:16 GMT. The two new variance pilots shared their 384 worlds; the first pilot had 256 worlds from the same seed and thus used a different draw. At variance 1/96 and 128 watched plus 512 further words the mean risks were 1.387 on Own, 1.774 on Twin, 3.640 on Teacher and 1.609 on normalized Classic. By 1,024 further words Classic led. Fix this physical variance, the 128 plus 512 budget, rate .9, deep word probability .25, independent starts, and all previous geometry. Primary confirmation uses seed 82201 and 1,536 independent worlds with two starts per world. Lock seven paired contrasts at 512: visible KL on fresh, twin, trialwise-better teacher/twin, exactly matched reflection and normalized classic minus Own; Bayesian writer excess on frozen reader minus Own; Bayesian root excess on frozen writer minus Own. Bootstrap whole teacher worlds with their paired starts and forks, using two-sided Bonferroni intervals for these seven contrasts. Report absolute true root improvement, medians, win fractions, TV, late crossover and Watching accuracy. Repeat the main comparison independently on seed 82202, 1,024 worlds.

Secondary mechanistic studies: use 768 worlds per panel. At seed 82203 replace only the generated data path with independently redrawn intermediate state and polarity, and separately break each, test the verdict without learned slopes, delay it, open coincidence for both sources, pass every trial, and swap a single layer of the two independently practicing writers. Keep the ordinary hierarchical evaluator fixed, including for flattened-proposal arms. At 82204 shuffle the deep target away from the shallow intersection in the generative prior, with matching Bayesian evaluation. At 82205 set the long-route probability to zero. At 82206 use the full population and an eight-word fork in 4,096 new worlds; freeze every weight on every visited route identically for the entire continuation, including inactive worlds in the overall result. At 82207 compare classic rates .45, .9, 1.35 and 1.8, decreasing-rate classic, and a classic learner that analytically integrates out the intermediate in wake. At 82208 check the easier hidden-transition variance 1/3 on the same primary time grid. At 82209 vary Watching allocation at fixed total counts, including 50+50 and 100+0. Archive the pilot and independent runs. These checks will be reported whether they favor the candidate or a competing method.

22:19 GMT. At the main endpoint the independent circuits beat fresh, twin, the quality controls and both freezes. The difference against normalized classic was smaller, and changing its rate to 1.35 overtook Own in the rate study. Own beat fresh in about half of starts. In two dimensions the expected physical coincidence for independent private displacements of variance S per coordinate, with calibrated lower cues at initialization, is 1/[2(1+S/V)], where V is the sensory disparity variance. Initializing both independent upper synapses at the root's conditional uncertainty S=1/3 instead of S=1.25² should allow more self-generated trials to train an initially unrelated reader. No synapses or random draws are shared. Test this physical scale in an exploratory 384-world panel, seed 82300, both transition variances 1/3 and 1/96, after 128 watched words. Compare the same endpoints, both freezes, tuned normalized classic and TV. If it improves the intended criteria, independently confirm it, including the controls that discriminate the mechanism.

22:21 GMT. The root-scale pilot reduced mean visible KL at the 512-word endpoint to .439 from 3.717 at the fork, against .483 for twin and .955 for classic with rate 1.35. The larger physical transition variance still favors normalized classic. Lock the root-scale, nearly rigid model as the final candidate. The confirmation uses 4,096 completely new teacher worlds (82401), followed by 2,048 more (82402), two independent starts per world and 128 watched plus 512 continuation words. All eight primary intervals in each panel include the seven original contrasts and normalized classic at rate 1.35. Show the original wider-start results too. Repeat the source, depth, verdict and upper-only freeze controls (82403, 1,024 worlds), the broken-prior and shallow-only controls (82404 and 82405, 768 each), invariant reconstruction (82406, 4,096), supplemental classic rates, sleep, wake and collapsed wake (82407, 768), budget grid (82409, 768), and a longer Watching stage of 512 words to assess partial acquisition at depth (82410, 768). Keep the original standard deviation .18 of the error in the shallow constraints throughout.

22:24 GMT. Test whether the upper developmental lag is needed on the identical full task. In 1,024 new matched worlds (82411), intervene once at the fork to align either both upper displacements or both lower template matrices with their true teacher values. Leave all weights plastic thereafter. Predict that fresh data wins when only shallow error remains and that Own still wins when only deep error remains. These are oracle interventions for diagnosis.

22:25 GMT. The independent-start own/twin gap replicated but was small. Test the spec's permitted common start while preserving the variance of the within-learner discrepancy. Add a private common Gaussian center of variance 1/3 to independent upper perturbations each of variance 1/3, equivalently use marginal variance 2/3 and within-learner correlation 1/2. Initially Own's mean coincidence is then unchanged, while the twin's declines from 1/[2(1+S/V)] to 1/[2(1+2S/V)] for calibrated templates. Use 1,536 new worlds at seed 82412, same 128+512 horizon and eight contrasts. Use the same seed and marginal variance with zero correlation as a separate control. The completely independent final candidate remains the main result.

## Reproduction

The persistent archive is `/nfs/gatsbystor/jbauer/generative-learning/results/constraint_intersection/study.zip`. It contains per-world curves, the protocol and source. Each run uses the local project environment. The formulas integrate out ancillary left landmarks and random angular shares. The independent audit checks the full Gaussian covariance, complete hidden-root KL, sensory code and posterior by a second calculation.

~~~bash
py=/var/tmp/jbauer/venvs/generative-learning/bin/python
out="$FAST_CACHE_DIR/constraint_intersection"
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
script=experiments/constraint_intersection.py
review=experiments/constraint_intersection_review.py
"$py" "$review" audit
run() {
    local name=$1 seed=$2 worlds=$3 watch=$4
    shift 4
    "$py" "$script" --out "$out/$name.npz" --seed "$seed" --worlds "$worlds" --watch "$watch" \
        --initial .5773502691896257 --hidden .010416666666666666 "$@"
}
main=(own teacher twin bounded reflected freeze_r freeze_w classic)
mechanism=(own teacher twin flat_own flat_noise flat_polarity no_slopes delayed open_teacher open_own blind swap_high swap_low)
rates=(own teacher classic classic_decay classic_half classic_fast classic_double collapsed)
run root_scale 82401 4096 128 --arms "${main[@]}" classic_fast
run root_replication 82402 2048 128 --arms "${main[@]}" classic_fast
run root_mechanism 82403 1024 128 --arms "${mechanism[@]}" freeze_upper_w freeze_upper_r
run root_broken 82404 768 128 --broken --arms own teacher twin
run root_shallow 82405 768 128 --p 0 --arms own teacher twin
run root_protected 82406 4096 8 --arms own teacher protected_own protected_teacher
run root_classic 82407 768 128 --arms "${rates[@]}" weak_classic wake sleep
run root_allocation 82409 768 128 --allocation
run root_long_watch 82410 768 512 --arms own teacher twin classic classic_fast freeze_r freeze_w
for layer in upper lower; do
    run root_align_"$layer" 82411 1024 128 --align "$layer" --arms own teacher twin
done
run center_paired 82412 1536 128 --initial .816496580927726 --coupling .5 --arms "${main[@]}" classic_fast
run center_independent 82412 1536 128 --initial .816496580927726 --arms "${main[@]}" classic_fast
for study in root_scale root_replication; do
    "$py" "$review" summary --source "$out" --study "$study"
done
"$py" "$review" figure --source "$out" --study root_scale --budget root_allocation --figure tex/figures/constraint_intersection
~~~

The archive itself may replace the directory in `--source`. The default continuation checkpoints are 0, 4, 16, 32, 64, 128, 256, 512 and 1,024 words. Score arrays use axes checkpoint, private start, teacher world and named metric. `quality_512` in the final panels contains time-averaged source KL for Own, source KL for the trialwise better stream, and its twin selection fraction. The budget array axes are continuation source (Own, Twin), own fraction, total words, private start, world, and metric (visible KL, true conditional-root KL). The earlier pilot files predate two auxiliary diagnostics. The shared learning and risk columns reproduce with the same commands.

~~~bash
wide() {
    local name=$1 seed=$2 worlds=$3 watch=$4
    shift 4
    run "$name" "$seed" "$worlds" "$watch" --initial 1.25 "$@"
}
pilot=(own teacher twin reflected freeze_r freeze_w classic flat_own no_slopes blind)
for w in 16 48 128; do wide pilot"$w" 82101 256 "$w" --hidden .3333333333333333 --arms "${pilot[@]}"; done
rigid=(own teacher twin bounded reflected freeze_r freeze_w classic classic_decay weak_classic open_teacher wake)
wide rigid32 82101 384 128 --hidden .03125 --arms "${rigid[@]}"
wide rigid96 82101 384 128 --arms "${rigid[@]}"
wide primary 82201 1536 128 --arms "${main[@]}" weak_classic wake sleep
wide replicate 82202 1024 128 --arms "${main[@]}"
wide mechanism 82203 768 128 --arms "${mechanism[@]}"
wide broken 82204 768 128 --broken --arms own teacher twin freeze_r freeze_w
wide one_level 82205 768 128 --p 0 --arms own teacher twin
wide protected 82206 4096 8 --arms own teacher protected_own protected_teacher
wide classic_rates 82207 768 128 --arms "${rates[@]}"
wide broad 82208 768 128 --hidden .3333333333333333 --arms own teacher twin classic freeze_r freeze_w
wide allocation 82209 768 128 --allocation
scale=(own teacher twin bounded reflected freeze_r freeze_w classic classic_fast classic_half classic_double collapsed)
run pilot_scale_thin 82300 384 128 --arms "${scale[@]}"
run pilot_scale_normal 82300 384 128 --hidden .3333333333333333 --arms "${scale[@]}"
~~~
