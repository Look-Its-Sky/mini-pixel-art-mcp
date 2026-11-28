use std::{fs, io::Cursor};

use pixelforge::{
    Error,
    core::{Edit, Sprite},
    project::Project,
};
use proptest::prelude::*;

#[test]
fn atomic_edits_history_and_indexed_export() {
    let root = tempfile::tempdir().unwrap();
    let mut project = Project::open(root.path()).unwrap();
    assert!(matches!(Project::open(root.path()), Err(Error::Busy)));
    let palette = vec![[10, 20, 30], [100, 110, 120]];
    project
        .replace(0, Sprite::new(3, 2, palette).unwrap())
        .unwrap();
    let first = Edit::Run {
        frame: 0,
        layer: 0,
        x: 0,
        y: 0,
        indices: vec![1, 2, 1],
    };
    let bad = Edit::Run {
        frame: 0,
        layer: 0,
        x: 0,
        y: 0,
        indices: vec![3],
    };
    let before = fs::read(root.path().join("project.json")).unwrap();
    assert!(project.edit(1, &[first, bad]).is_err());
    assert_eq!(before, fs::read(root.path().join("project.json")).unwrap());
    assert_eq!(project.sprite().unwrap().compose(0).unwrap(), [0; 6]);

    project
        .edit(
            1,
            &[
                Edit::Run {
                    frame: 0,
                    layer: 0,
                    x: 0,
                    y: 0,
                    indices: vec![1, 2, 1],
                },
                Edit::AddLayer {
                    name: "detail".into(),
                },
                Edit::Run {
                    frame: 0,
                    layer: 1,
                    x: 2,
                    y: 0,
                    indices: vec![2],
                },
                Edit::DuplicateFrame {
                    frame: 0,
                    duration_ms: 80,
                },
                Edit::Translate {
                    frame: 1,
                    layer: 0,
                    dx: 0,
                    dy: 1,
                },
            ],
        )
        .unwrap();
    assert!(matches!(project.history(1, false), Err(Error::Conflict)));
    project.history(2, false).unwrap();
    assert_eq!(project.sprite().unwrap().frame_count(), 1);
    project.history(3, true).unwrap();
    let (_, preview) = project.pixel_preview(0, 2).unwrap();
    assert_eq!(
        indices(&preview),
        [
            1, 1, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        ]
    );
    drop(project);

    let project = Project::open(root.path()).unwrap();
    assert_eq!(project.info()["revision"], 4);
    assert_eq!(project.info()["can_undo"], false);
    assert!(project.export(4, "../escape", 2).is_err());
    project.export(4, "walk", 2).unwrap();
    assert!(project.export(4, "walk", 2).is_err());
    let export = root.path().join("export-walk");
    assert_eq!(
        indices(&fs::read(export.join("sprite.png")).unwrap()),
        [1, 2, 2, 0, 0, 0]
    );
    assert_eq!(
        indices(&fs::read(export.join("sheet.png")).unwrap()),
        [1, 2, 2, 0, 0, 2, 0, 0, 0, 1, 2, 1]
    );
    let atlas: serde_json::Value =
        serde_json::from_slice(&fs::read(export.join("atlas.json")).unwrap()).unwrap();
    assert_eq!(
        atlas["frames"][1],
        serde_json::json!({"x":3,"y":0,"w":3,"h":2,"duration_ms":80})
    );
}

fn indices(bytes: &[u8]) -> Vec<u8> {
    let mut reader = png::Decoder::new(Cursor::new(bytes)).read_info().unwrap();
    assert_eq!(reader.info().color_type, png::ColorType::Indexed);
    assert_eq!(reader.info().trns.as_deref(), Some(&[0][..]));
    let mut output = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut output).unwrap();
    output.truncate(info.buffer_size());
    output
}

#[test]
fn rejects_invalid_or_symlinked_snapshot() {
    let root = tempfile::tempdir().unwrap();
    let outside = tempfile::NamedTempFile::new().unwrap();
    let path = root.path().join("project.json");
    std::os::unix::fs::symlink(outside.path(), &path).unwrap();
    assert!(Project::open(root.path()).is_err());
    fs::remove_file(&path).unwrap();
    fs::write(&path, br#"{"version":1,"revision":5,"sprite":{"width":1,"height":1,"palette":[[1,1,1]],"layers":[{"name":"base","visible":true}],"frames":[{"duration_ms":100,"cels":[[2]]}],"provenance":null}}"#).unwrap();
    assert!(Project::open(root.path()).is_err());
}

proptest! {
    #[test]
    fn flipping_twice_preserves_exact_indices(row in proptest::collection::vec(0u8..=3, 1..=64)) {
        let base = Sprite::new(row.len() as u16, 1, vec![[0; 3], [1; 3], [2; 3]]).unwrap();
        let mut reversed = row.clone();
        reversed.reverse();
        let flipped = base.edited(&[
            Edit::Run { frame: 0, layer: 0, x: 0, y: 0, indices: row.clone() },
            Edit::FlipX { frame: 0, layer: 0 },
        ]).unwrap();
        prop_assert_eq!(flipped.compose(0).unwrap(), reversed);
        let twice = flipped.edited(&[Edit::FlipX { frame: 0, layer: 0 }]).unwrap();
        prop_assert_eq!(twice.compose(0).unwrap(), row);
    }
}
