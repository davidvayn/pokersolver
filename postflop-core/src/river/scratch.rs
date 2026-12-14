//! Session-local traversal storage, reused across siblings and updates. This is
//! not a value cache: each entry is overwritten before it can be read again.
use super::tree::Node;
use crate::rules::Phase;

pub(super) struct Frame {
    pub policy: Vec<f64>,
    pub own: Vec<f64>,
    pub other: Vec<f64>,
    pub children: Vec<f64>,
    pub masses: Vec<f64>,
}
pub(super) struct EvalFrame {
    pub policy: Vec<f64>,
    pub other: Vec<f64>,
    pub child: Vec<f64>,
    pub response: Vec<f64>,
    pub masses: Vec<f64>,
    // Enabled by the coordinator only at selected decision nodes. Other
    // frames, including the parallel chance workers, have no capture buffers.
    pub action_values: Vec<ProfileActionValues>,
}

pub(super) struct ProfileActionValues {
    pub node_id: usize,
    pub values: Vec<Vec<f64>>,
}
impl ProfileActionValues {
    pub fn new(node_id: usize, actions: usize, rows: usize) -> Self {
        Self {
            node_id,
            values: (0..actions).map(|_| vec![0.0; rows]).collect(),
        }
    }

    pub fn bytes(actions: usize, rows: usize) -> usize {
        std::mem::size_of::<Self>()
            + actions * (std::mem::size_of::<Vec<f64>>() + rows * std::mem::size_of::<f64>())
    }
}
pub(super) fn evaluation(training: &[Frame], parallel: bool) -> Vec<EvalFrame> {
    training
        .iter()
        .map(|frame| EvalFrame {
            policy: vec![0.0; frame.policy.len()],
            other: vec![0.0; frame.other.len()],
            child: vec![
                0.0;
                if parallel {
                    frame.children.len()
                } else {
                    frame.own.len()
                }
            ],
            response: vec![
                0.0;
                if parallel {
                    frame.children.len()
                } else {
                    frame.own.len()
                }
            ],
            masses: vec![0.0; frame.masses.len()],
            action_values: Vec::new(),
        })
        .collect()
}

#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(super) struct ParallelFrame {
    pub frames: Vec<Frame>,
    pub evaluation: Vec<EvalFrame>,
    pub own: Vec<f64>,
    pub other: Vec<f64>,
}
pub(super) fn parallel_frames(nodes: &[Node], rows: usize, count: usize) -> Vec<ParallelFrame> {
    (0..count)
        .map(|_| {
            let frames = frames(nodes, rows, false);
            let evaluation = evaluation(&frames, false);
            ParallelFrame {
                frames,
                evaluation,
                own: vec![0.0; rows],
                other: vec![0.0; rows],
            }
        })
        .collect()
}
pub(super) fn frames(nodes: &[Node], rows: usize, parallel: bool) -> Vec<Frame> {
    fn visit(
        nodes: &[Node],
        id: usize,
        depth: usize,
        widths: &mut Vec<(usize, usize)>,
        parallel: bool,
    ) {
        if widths.len() <= depth {
            widths.push((1, 1));
        }
        if nodes[id].state.phase == Phase::Decision {
            widths[depth].0 = widths[depth].0.max(nodes[id].children.len());
            widths[depth].1 = widths[depth].1.max(nodes[id].children.len());
        } else if parallel && nodes[id].state.phase == Phase::Chance {
            widths[depth].1 = widths[depth].1.max(nodes[id].children.len());
        }
        for &child in &nodes[id].children {
            visit(nodes, child, depth + 1, widths, parallel);
        }
    }
    let mut widths = Vec::new();
    visit(nodes, 0, 0, &mut widths, parallel);
    widths
        .into_iter()
        .map(|(width, children)| Frame {
            policy: vec![0.0; rows * width],
            own: vec![0.0; rows],
            other: vec![0.0; rows],
            children: vec![0.0; rows * children],
            masses: vec![0.0; rows],
        })
        .collect()
}
