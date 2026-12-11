"""Meta-World worker exposing shelf opening, support and finger contact."""

import mujoco
import numpy as np

from metaworld_worker import benchmark_worker


class ShelfWorld(benchmark_worker.MetaWorld):
    def observation(self):
        result = super().observation()
        env = self.env.unwrapped
        model, data = env.model, env.data
        if not hasattr(self, "shelf_board"):
            # Shelf boards are axis-aligned collision boxes attached to the goal site's body.
            # Take the highest horizontal board below the placement goal.
            body = model.site("goal").bodyid.item()
            boards = [i for i in np.flatnonzero(model.geom_bodyid == body)
                      if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX
                      and model.geom_size[i, 2] < min(model.geom_size[i, :2])
                      and data.geom_xpos[i, 2] + model.geom_size[i, 2] <= result["goal"][2]]
            self.shelf_board = max(boards, key=lambda i: data.geom_xpos[i, 2] + model.geom_size[i, 2])
        board = self.shelf_board
        center, size = data.geom_xpos[board], model.geom_size[board]
        obj = model.geom("objGeom").id
        half = np.abs(data.geom_xmat[obj].reshape(3, 3)) @ model.geom_size[obj]
        pads = {model.geom("leftpad_geom").id, model.geom("rightpad_geom").id}
        supported = finger_contact = False
        for contact in data.contact:
            if obj not in (contact.geom1, contact.geom2) or contact.dist > 0:
                continue
            other = contact.geom2 if contact.geom1 == obj else contact.geom1
            toward_object = contact.frame[:3] * (1 if contact.geom2 == obj else -1)
            supported |= other == board and toward_object[2] > 0.5
            finger_contact |= other in pads and toward_object[1] > 0.5
        edge = center[1] - size[1]
        result["shelf_geometry"] = {
            "shelf_front_y_mm": round(edge * 1000, 2),
            "entrance_approach_y_mm": round((edge - half[1]) * 1000, 2),
            "supported_object_center_z_mm": round((center[2] + size[2] + half[2]) * 1000, 2),
            "object_supported_by_shelf": bool(supported),
            "finger_contacts_entrance_side_of_object": bool(finger_contact),
        }
        return result


if __name__ == "__main__":
    benchmark_worker.MetaWorld = ShelfWorld
    benchmark_worker.main()
